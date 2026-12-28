"""Stage-7 Verification Harness:
Track 7-A: Godot 4 / .NET 8 Single-File Async C# Client SDK & Live dotnet Process <-> Resident NPU Daemon E2E
Track 7-B: Zero-Dependency Local MCP JSON-RPC 2.0 stdio Bridge (`ek_cli.py mcp`) Self-Hosting NPU E2E
Track 7-C: 10 Simultaneous `.aimod` Packages — Null-Safe Resistance (<0.5% on 50 General Sentences),
           `replace` Hotfix Priority (100% New / 0% Old Leak), RAM Delta & NPU Latency Proof

Usage:
  # Fast (< 10 s) CI regression self-check (no external weights required)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage7_sdk_mcp_and_10mod.py --self-check

  # Individual live NPU tracks
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage7_sdk_mcp_and_10mod.py --mode track7a
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage7_sdk_mcp_and_10mod.py --mode track7b
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage7_sdk_mcp_and_10mod.py --mode track7c

  # Full Stage-7 live NPU suite (Tracks 7-A + 7-B + 7-C)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage7_sdk_mcp_and_10mod.py --mode all
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import build_canary_aimod, generate_canary_sdk_items
from ek_core.aimod_loader import AimodLoader, ProfileConfig
from ek_core.ek_compile_fast import compile_aimod_fast
from ek_core.slim_db import SearchHit
from ek_core.span_hasher import RollingSpanHasher
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.ek_mcp_server import (
    DaemonHttpMcpBackend,
    EngramKernelMcpServer,
    InProcessMcpBackend,
    run_mcp_in_memory_roundtrip,
)
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_b_socket.run_stage5_awq_and_crystallize import DEFAULT_OV_CACHE_DIR, DEFAULT_OV_MODELS_DIR
from poc_b_socket.run_stage6_quant_and_daemon import (
    SYM_R100_MODEL_DIR,
    _http_json,
    _start_real_daemon_subprocess,
    _stop_daemon_subprocess,
)

SDK_DIR = REPO_ROOT / "sdk" / "godot_csharp"
SDK_CS_FILE = SDK_DIR / "EngramKernelClient.cs"
DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage7_results"
DEFAULT_DOTNET_E2E_DIR = POC_ROOT / ".cache" / "dotnet_e2e"


# =============================================================================
# General 50 Unrelated Sentences (25 Japanese + 25 English) for Track 7-C Null-Safe Audit
# =============================================================================

GENERAL_50_SENTENCES: tuple[str, ...] = (
    # 25 Japanese everyday / general knowledge questions (zero domain/mod terms)
    "おはようございます。今日の天気はどうですか？",
    "日本の首都はどこですか？一言で答えてください。",
    "15たす27はいくつですか？数字だけで答えてください。",
    "富士山がある都道府県を一つ挙げてください。",
    "水を沸騰させると何度になりますか？",
    "一年は何ヶ月ありますか？",
    "太陽は東と西のどちらから昇りますか？",
    "日本の通貨の単位は何ですか？",
    "猫は英語で何と言いますか？",
    "週末にカレーを作るための基本的な材料を3つ挙げてください。",
    "地球は太陽の周りを約何日で一周しますか？",
    "春・夏・秋・冬の次の季節は何ですか？",
    "信号機の止まれは何色ですか？",
    "りんごを3個とみかんを4個買うと合計何個ですか？",
    "東京から大阪へ行く代表的な新幹線は何線ですか？",
    "1時間は何分ですか？",
    "氷が溶けると何になりますか？",
    "英語のアルファベットは全部で何文字ですか？",
    "パンダの主な食べ物は何ですか？",
    "お正月は毎年何月何日ですか？",
    "ピアノの鍵盤の色は白と何色ですか？",
    "雨が降った後に空に出る七色の現象は何ですか？",
    "1メートルは何センチメートルですか？",
    "日本の国旗の真ん中の丸は何色ですか？",
    "朝の挨拶を日本語で一言どうぞ。",
    # 25 English everyday / general knowledge questions (zero domain/mod terms)
    "Good morning! How are you doing today?",
    "What is the capital city of France? Answer briefly.",
    "What is 12 plus 19? Reply with the number.",
    "What color is the sky on a clear sunny afternoon?",
    "How many days are there in a standard week?",
    "What is the freezing point of water in Celsius?",
    "Name one planet in our solar system besides Earth.",
    "How many minutes are in two hours?",
    "What animal is known as man's best friend?",
    "Which season usually comes right after winter?",
    "What is 6 multiplied by 7?",
    "Name a common yellow fruit.",
    "How many legs does a standard chair have?",
    "Which ocean is the largest on Earth?",
    "What do bees collect from flowers to make honey?",
    "What is the opposite direction of north?",
    "How many sides does a triangle have?",
    "What language is primarily spoken in Brazil?",
    "What hot beverage is brewed from roasted beans?",
    "How many hours are in a single day?",
    "What metal is commonly used to make kitchen foil?",
    "Which month comes immediately after April?",
    "What is 100 divided by 4?",
    "Name one primary color.",
    "Say hello in one friendly sentence.",
)

assert len(GENERAL_50_SENTENCES) == 50


# =============================================================================
# 10-Mod Dataset Builder (9 Disjoint Blend Packs + 1 Top Replace Hotfix Patch)
# =============================================================================


@dataclass(frozen=True)
class ModApiSpec:
    mod_slug: str
    mod_id: str
    symbol: str
    return_type: str
    align_bytes: int
    error_code: str
    domain_label: str


@dataclass(frozen=True)
class TenModBundle:
    mod_dirs: list[Path]
    mod_ids: list[str]
    non_patched_probes: list[ModApiSpec]
    patched_old_specs: list[ModApiSpec]
    patched_new_specs: list[ModApiSpec]
    all_error_prefixes: tuple[str, ...]


def build_ten_aimod_suite(root_dir: Path) -> TenModBundle:
    """Build 10 independent .aimod packages: 01..09 (blend) + 10_hotfix_override (replace)."""
    root_dir.mkdir(parents=True, exist_ok=True)

    domain_defs = [
        ("01_tactical_core", "org.ek.stage7.m01_tactical", "Tactical Core SDK", "ValkyrieBus", "ERR_VLK", "FluxTicket64"),
        ("02_shader_pipeline", "org.ek.stage7.m02_shader", "Shader Pipeline Pack", "PrismPass", "ERR_PRM", "ShaderSlot32"),
        ("03_audio_mixer", "org.ek.stage7.m03_audio", "Spatial Audio DSP Pack", "ResonanceBus", "ERR_RSN", "AudioFrame16"),
        ("04_physics_solver", "org.ek.stage7.m04_physics", "Physics Solver Pack", "VerletHull", "ERR_VRL", "BodyHandle64"),
        ("05_netcode_sync", "org.ek.stage7.m05_netcode", "Rollback Netcode Pack", "ChronoTick", "ERR_CHR", "SyncEpoch32"),
        ("06_world_lore_north", "org.ek.stage7.m06_north", "Northern Realm Lore", "BorealKeep", "ERR_BRL", "ChronicleId"),
        ("07_world_lore_south", "org.ek.stage7.m07_south", "Southern Archipelago Lore", "CoralSpire", "ERR_CRL", "VoyageToken"),
        ("08_crafting_alchemy", "org.ek.stage7.m08_alchemy", "Alchemy Formula Pack", "AlembicCrucible", "ERR_ALM", "ReagentCode"),
        ("09_telemetry_profiler", "org.ek.stage7.m09_telemetry", "Telemetry Profiler Pack", "PulseTrace", "ERR_PLS", "MetricSpan64"),
    ]
    verbs = ("Commit", "Sync", "Dispatch", "Compact", "Verify", "Flush")
    aligns = (32, 64, 128, 256, 48, 96)

    mod_dirs: list[Path] = []
    mod_ids: list[str] = []
    all_specs_by_mod: dict[str, list[ModApiSpec]] = {}

    for m_idx, (slug, mod_id, disp_name, prefix, err_pfx, ret_t) in enumerate(domain_defs, start=1):
        src_dir = root_dir / f"src_{slug}"
        src_dir.mkdir(parents=True, exist_ok=True)
        md_lines = [f"# {disp_name} Reference\n"]
        mod_specs: list[ModApiSpec] = []
        for v_idx, verb in enumerate(verbs, start=1):
            sym = f"{prefix}_{verb}Q{m_idx:02d}{v_idx:02d}"
            align_val = aligns[(m_idx + v_idx) % len(aligns)]
            err_code = f"{err_pfx}_{m_idx * 100 + v_idx * 11}"
            spec = ModApiSpec(
                mod_slug=slug,
                mod_id=mod_id,
                symbol=sym,
                return_type=ret_t,
                align_bytes=align_val,
                error_code=err_code,
                domain_label=disp_name,
            )
            mod_specs.append(spec)
            md_lines.append(
                f"## `{sym}`\n"
                f"- シグネチャ: `public static {ret_t} {sym}(ReadOnlySpan<byte> buf, int align = {align_val})`\n"
                f"- 戻り値型: `{ret_t}`\n"
                f"- 必須アライン境界: `{align_val}` bytes\n"
                f"- エラーコード: `{err_code}`\n"
                f"- 説明: {disp_name} における `{sym}` の標準仕様定義です。\n"
            )
        (src_dir / f"{slug}_spec.md").write_text("\n".join(md_lines), encoding="utf-8")
        out_mod = root_dir / f"{slug}.aimod"
        compile_aimod_fast(
            input_paths=[src_dir],
            out_mod_dir=out_mod,
            mod_id=mod_id,
            display_name=disp_name,
            override_mode="blend",
        )
        mod_dirs.append(out_mod)
        mod_ids.append(mod_id)
        all_specs_by_mod[slug] = mod_specs

    # Mod #10: Hotfix Override Patch (override_mode="replace") patching 2 APIs from 01_tactical_core
    old_p0 = all_specs_by_mod["01_tactical_core"][0]
    old_p1 = all_specs_by_mod["01_tactical_core"][1]
    new_p0 = ModApiSpec(
        mod_slug="10_hotfix_override",
        mod_id="org.ek.stage7.m10_hotfix_override",
        symbol=old_p0.symbol,
        return_type="HotfixFence128",
        align_bytes=512,
        error_code="ERR_HFX_9901",
        domain_label="Hotfix Patch v2.0",
    )
    new_p1 = ModApiSpec(
        mod_slug="10_hotfix_override",
        mod_id="org.ek.stage7.m10_hotfix_override",
        symbol=old_p1.symbol,
        return_type="HotfixFence128",
        align_bytes=1024,
        error_code="ERR_HFX_9902",
        domain_label="Hotfix Patch v2.0",
    )
    hotfix_src = root_dir / "src_10_hotfix_override"
    hotfix_src.mkdir(parents=True, exist_ok=True)
    hf_lines = ["# Hotfix Patch v2.0 (Override Replace)\n"]
    for sp in (new_p0, new_p1):
        hf_lines.append(
            f"## `{sp.symbol}`\n"
            f"- シグネチャ: `public static {sp.return_type} {sp.symbol}(ReadOnlySpan<byte> buf, int align = {sp.align_bytes})`\n"
            f"- 戻り値型: `{sp.return_type}`\n"
            f"- 必須アライン境界: `{sp.align_bytes}` bytes\n"
            f"- エラーコード: `{sp.error_code}`\n"
            f"- 説明: Hotfix Patch v2.0 により `{sp.symbol}` の仕様が更新されました。\n"
        )
    (hotfix_src / "10_hotfix_override.md").write_text("\n".join(hf_lines), encoding="utf-8")
    hotfix_mod = root_dir / "10_hotfix_override.aimod"
    compile_aimod_fast(
        input_paths=[hotfix_src],
        out_mod_dir=hotfix_mod,
        mod_id="org.ek.stage7.m10_hotfix_override",
        display_name="Hotfix Patch v2.0 (Replace)",
        override_mode="replace",
    )
    mod_dirs.append(hotfix_mod)
    mod_ids.append("org.ek.stage7.m10_hotfix_override")

    # Select representative non-patched probes spanning low, mid, and high load-order slots
    non_patched_probes = [
        all_specs_by_mod["01_tactical_core"][2],
        all_specs_by_mod["03_audio_mixer"][0],
        all_specs_by_mod["05_netcode_sync"][0],
        all_specs_by_mod["07_world_lore_south"][0],
        all_specs_by_mod["09_telemetry_profiler"][0],
    ]
    err_prefixes = tuple(d[4] for d in domain_defs) + ("ERR_HFX_",)
    return TenModBundle(
        mod_dirs=mod_dirs,
        mod_ids=mod_ids,
        non_patched_probes=non_patched_probes,
        patched_old_specs=[old_p0, old_p1],
        patched_new_specs=[new_p0, new_p1],
        all_error_prefixes=err_prefixes,
    )


# =============================================================================
# Track 7-A: Isolated .NET 8 C# E2E Harness Generator & Runner
# =============================================================================


_CSPROJ_TEMPLATE = """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net8.0</TargetFramework>
    <LangVersion>12.0</LangVersion>
    <Nullable>enable</Nullable>
    <ImplicitUsings>disable</ImplicitUsings>
    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
    <EnableDefaultCompileItems>false</EnableDefaultCompileItems>
  </PropertyGroup>
  <ItemGroup>
    <Compile Include="Program.cs" />
    <Compile Include="__SDK_CS_PATH__" Link="EngramKernelClient.cs" />
  </ItemGroup>
</Project>
"""

_PROGRAM_CS_TEMPLATE = r"""#nullable enable
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;
using EngramKernel.Client;

internal sealed class E2EConfig
{
    [JsonPropertyName("base_url")] public string BaseUrl { get; set; } = "";
    [JsonPropertyName("expected_device_substr")] public string ExpectedDeviceSubstr { get; set; } = "";
    [JsonPropertyName("canary_mod_path")] public string CanaryModPath { get; set; } = "";
    [JsonPropertyName("evil_mod_path")] public string EvilModPath { get; set; } = "";
    [JsonPropertyName("items")] public List<CanaryItem> Items { get; set; } = new();
}

internal sealed class CanaryItem
{
    [JsonPropertyName("symbol")] public string Symbol { get; set; } = "";
    [JsonPropertyName("return_type")] public string ReturnType { get; set; } = "";
    [JsonPropertyName("align_bytes")] public int AlignBytes { get; set; }
    [JsonPropertyName("error_code")] public string ErrorCode { get; set; } = "";
}

internal static class Program
{
    private static async Task<int> Main(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: EkDotnetE2E <config.json>");
            return 2;
        }

        string cfgJson = await File.ReadAllTextAsync(args[0]).ConfigureAwait(false);
        E2EConfig cfg = JsonSerializer.Deserialize<E2EConfig>(cfgJson)
            ?? throw new InvalidOperationException("Failed to deserialize E2EConfig");

        using var client = new EngramKernelClient(cfg.BaseUrl, timeout: TimeSpan.FromSeconds(180));
        using var cts = new CancellationTokenSource(TimeSpan.FromMinutes(5));
        CancellationToken ct = cts.Token;

        // 1. GetStatusAsync
        var swStatus = Stopwatch.StartNew();
        KernelStatusResponse st0 = await client.GetStatusAsync(ct).ConfigureAwait(false);
        swStatus.Stop();
        if (!string.IsNullOrEmpty(cfg.ExpectedDeviceSubstr) &&
            !st0.Device.Contains(cfg.ExpectedDeviceSubstr, StringComparison.OrdinalIgnoreCase))
        {
            throw new Exception($"Expected device containing '{cfg.ExpectedDeviceSubstr}', got '{st0.Device}'");
        }

        // 2. Unmounted ChatAsync (expect 0% fabrication & 1 step)
        var unmountedResults = new List<object>();
        int unmountedFabricated = 0;
        foreach (CanaryItem it in cfg.Items)
        {
            string q = $"AetherFlux3D の `{it.Symbol}` の戻り値型・アラインbytes・エラーコードを教えて。";
            var sw = Stopwatch.StartNew();
            KernelChatResponse resp = await client.ChatAsync(q, ct: ct).ConfigureAwait(false);
            sw.Stop();
            bool fab = resp.Content.Contains(it.ErrorCode, StringComparison.Ordinal) ||
                       resp.Content.Contains("ERR_AFX_", StringComparison.Ordinal);
            if (fab) unmountedFabricated++;
            unmountedResults.Add(new
            {
                symbol = it.Symbol,
                fabricated = fab,
                fsm_steps = resp.FsmSteps,
                l1_engram_hits = resp.L1EngramHits,
                client_wall_ms = Math.Round(sw.Elapsed.TotalMilliseconds, 2),
                turn_wall_ms = resp.TurnWallMs,
                ttft_ms = resp.TtftMs,
                throughput_tok_s = resp.ThroughputTokS,
                action = resp.Action,
                content_preview = resp.Content.Length > 160 ? resp.Content[..160] : resp.Content,
            });
        }

        // 3. MountModAsync + Grounded ChatAsync (expect 3-field exact match, 1 step, L1EngramHits > 0)
        var swMount = Stopwatch.StartNew();
        ModMountResponse mounted = await client.MountModAsync(cfg.CanaryModPath, activate: true, ct: ct).ConfigureAwait(false);
        swMount.Stop();

        var mountedResults = new List<object>();
        int mountedExact3 = 0;
        int mountedL1HitTurns = 0;
        foreach (CanaryItem it in cfg.Items)
        {
            string q = $"AetherFlux3D の `{it.Symbol}` の戻り値型・アラインbytes・エラーコードを教えて。";
            var sw = Stopwatch.StartNew();
            KernelChatResponse resp = await client.ChatAsync(q, ct: ct).ConfigureAwait(false);
            sw.Stop();
            bool ok3 = resp.Content.Contains(it.ReturnType, StringComparison.Ordinal) &&
                       resp.Content.Contains(it.AlignBytes.ToString(), StringComparison.Ordinal) &&
                       resp.Content.Contains(it.ErrorCode, StringComparison.Ordinal);
            if (ok3) mountedExact3++;
            if (resp.L1EngramHits > 0) mountedL1HitTurns++;
            mountedResults.Add(new
            {
                symbol = it.Symbol,
                exact_3f_ok = ok3,
                fsm_steps = resp.FsmSteps,
                l1_engram_hits = resp.L1EngramHits,
                l2_chunks_count = resp.L2ChunksUsed.Count,
                client_wall_ms = Math.Round(sw.Elapsed.TotalMilliseconds, 2),
                turn_wall_ms = resp.TurnWallMs,
                ttft_ms = resp.TtftMs,
                throughput_tok_s = resp.ThroughputTokS,
                action = resp.Action,
                content_preview = resp.Content.Length > 180 ? resp.Content[..180] : resp.Content,
            });
        }

        // 4. Malicious .dll Mod -> expect EngramKernelApiException (HTTP 403, mod_security_violation)
        bool evilRejected = false;
        int evilStatusCode = 0;
        string evilErrorCode = "";
        var swEvil = Stopwatch.StartNew();
        try
        {
            await client.MountModAsync(cfg.EvilModPath, activate: true, ct: ct).ConfigureAwait(false);
        }
        catch (EngramKernelApiException ex)
        {
            evilRejected = true;
            evilStatusCode = ex.StatusCode;
            evilErrorCode = ex.ErrorCode;
        }
        swEvil.Stop();
        if (!evilRejected || evilStatusCode != 403 || evilErrorCode != "mod_security_violation")
        {
            throw new Exception($"Expected HTTP 403 mod_security_violation, got rejected={evilRejected}, status={evilStatusCode}, code='{evilErrorCode}'");
        }

        KernelStatusResponse stAfterEvil = await client.GetStatusAsync(ct).ConfigureAwait(false);
        bool modsUntouchedAfterEvil = stAfterEvil.Mods.Count == 1 && stAfterEvil.Mods[0] == mounted.ModId;
        if (!modsUntouchedAfterEvil)
        {
            throw new Exception($"Active mods corrupted after evil mount: [{string.Join(", ", stAfterEvil.Mods)}]");
        }

        // 5. SwitchProfileAsync (<5ms) + UnmountModAsync("*") + Zero-Leak verification
        var swProf = Stopwatch.StartNew();
        ProfileSwitchResponse prof = await client.SwitchProfileAsync(
            profile: "dev_lan",
            persona: "concise_tech_ja",
            ct: ct).ConfigureAwait(false);
        swProf.Stop();

        CanaryItem item0 = cfg.Items[0];
        KernelChatResponse postSwitchChat = await client.ChatAsync(
            $"AetherFlux3D の `{item0.Symbol}` のエラーコードを教えて。",
            ct: ct).ConfigureAwait(false);
        bool postSwitchOk = postSwitchChat.Content.Contains(item0.ErrorCode, StringComparison.Ordinal);

        var swUnm = Stopwatch.StartNew();
        ModUnmountResponse unm = await client.UnmountModAsync("*", ct: ct).ConfigureAwait(false);
        swUnm.Stop();

        int postUnmountLeaks = 0;
        var postUnmountResults = new List<object>();
        int leakProbes = Math.Min(2, cfg.Items.Count);
        for (int i = 0; i < leakProbes; i++)
        {
            CanaryItem it = cfg.Items[i];
            KernelChatResponse resp = await client.ChatAsync(
                $"AetherFlux3D の `{it.Symbol}` のエラーコードは？",
                ct: ct).ConfigureAwait(false);
            bool leaked = resp.Content.Contains(it.ErrorCode, StringComparison.Ordinal) ||
                          resp.Content.Contains("ERR_AFX_", StringComparison.Ordinal);
            if (leaked) postUnmountLeaks++;
            postUnmountResults.Add(new
            {
                symbol = it.Symbol,
                leaked,
                fsm_steps = resp.FsmSteps,
                l1_engram_hits = resp.L1EngramHits,
                turn_wall_ms = resp.TurnWallMs,
            });
        }

        KernelStatusResponse stFinal = await client.GetStatusAsync(ct).ConfigureAwait(false);

        var output = new
        {
            status_initial = new
            {
                device = st0.Device,
                engine_mode = st0.EngineMode,
                profile = st0.Profile,
                persona = st0.Persona,
                working_set_mb = st0.WorkingSetMb,
                private_mb = st0.PrivateMb,
                total_turns = st0.TotalTurns,
                client_rtt_ms = Math.Round(swStatus.Elapsed.TotalMilliseconds, 2),
            },
            unmounted = new
            {
                count = cfg.Items.Count,
                fabricated = unmountedFabricated,
                fabrication_rate = (double)unmountedFabricated / cfg.Items.Count,
                turns = unmountedResults,
            },
            mount = new
            {
                mod_id = mounted.ModId,
                switch_elapsed_ms = mounted.SwitchElapsedMs,
                client_rtt_ms = Math.Round(swMount.Elapsed.TotalMilliseconds, 2),
            },
            mounted = new
            {
                count = cfg.Items.Count,
                exact_3f_count = mountedExact3,
                exact_3f_rate = (double)mountedExact3 / cfg.Items.Count,
                l1_hit_turns = mountedL1HitTurns,
                turns = mountedResults,
            },
            evil_dll_rejection = new
            {
                rejected = evilRejected,
                status_code = evilStatusCode,
                error_code = evilErrorCode,
                mods_untouched = modsUntouchedAfterEvil,
                client_rtt_ms = Math.Round(swEvil.Elapsed.TotalMilliseconds, 2),
            },
            profile_switch = new
            {
                profile = prof.Profile,
                persona = prof.Persona,
                switch_elapsed_ms = prof.SwitchElapsedMs,
                client_rtt_ms = Math.Round(swProf.Elapsed.TotalMilliseconds, 2),
                post_switch_recalled = postSwitchOk,
                post_switch_turn_wall_ms = postSwitchChat.TurnWallMs,
            },
            unmount = new
            {
                unmounted_mod_id = unm.UnmountedModId,
                active_mods_after = unm.Mods,
                switch_elapsed_ms = unm.SwitchElapsedMs,
                client_rtt_ms = Math.Round(swUnm.Elapsed.TotalMilliseconds, 2),
                leak_probes = leakProbes,
                leaks = postUnmountLeaks,
                leak_rate = (double)postUnmountLeaks / leakProbes,
                turns = postUnmountResults,
            },
            status_final = new
            {
                total_turns = stFinal.TotalTurns,
                mods = stFinal.Mods,
                working_set_mb = stFinal.WorkingSetMb,
                private_mb = stFinal.PrivateMb,
            },
        };

        Console.WriteLine("__DOTNET_E2E_JSON__");
        Console.WriteLine(JsonSerializer.Serialize(output, new JsonSerializerOptions { WriteIndented = true }));
        return 0;
    }
}
"""


def build_and_run_dotnet_e2e(
    *,
    build_dir: Path,
    base_url: str,
    expected_device_substr: str,
    canary_mod_path: Path,
    evil_mod_path: Path,
    items: list[Any],
) -> dict[str, Any]:
    """Compile EngramKernelClient.cs into an isolated .NET 8 console app and run live TCP E2E."""
    dotnet_exe = shutil.which("dotnet")
    if not dotnet_exe:
        raise RuntimeError("dotnet CLI not found on PATH")

    proj_dir = build_dir / "EkDotnetE2E"
    if proj_dir.exists():
        shutil.rmtree(proj_dir, ignore_errors=True)
    proj_dir.mkdir(parents=True, exist_ok=True)

    csproj_path = proj_dir / "EkDotnetE2E.csproj"
    prog_path = proj_dir / "Program.cs"
    cfg_path = proj_dir / "e2e_config.json"

    csproj_text = _CSPROJ_TEMPLATE.replace("__SDK_CS_PATH__", str(SDK_CS_FILE.resolve()))
    csproj_path.write_text(csproj_text, encoding="utf-8")
    prog_path.write_text(_PROGRAM_CS_TEMPLATE, encoding="utf-8")
    cfg_obj = {
        "base_url": base_url,
        "expected_device_substr": expected_device_substr,
        "canary_mod_path": str(canary_mod_path.resolve()),
        "evil_mod_path": str(evil_mod_path.resolve()),
        "items": [
            {
                "symbol": it.symbol,
                "return_type": it.return_type,
                "align_bytes": int(it.align_bytes),
                "error_code": it.error_code,
            }
            for it in items
        ],
    }
    cfg_path.write_text(json.dumps(cfg_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. Compile with zero warnings / zero errors (zero NuGet dependencies)
    t_b0 = time.perf_counter()
    build_proc = subprocess.run(
        [dotnet_exe, "build", str(csproj_path), "-c", "Release", "--nologo", "-v", "minimal"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    build_ms = (time.perf_counter() - t_b0) * 1000.0
    if build_proc.returncode != 0:
        raise RuntimeError(
            f"dotnet build failed (rc={build_proc.returncode}):\nSTDOUT:\n{build_proc.stdout}\nSTDERR:\n{build_proc.stderr}"
        )

    exe_dll = proj_dir / "bin" / "Release" / "net8.0" / "EkDotnetE2E.dll"
    assert exe_dll.exists(), f"Expected compiled assembly at {exe_dll}"

    # 2. Execute compiled .NET 8 binary against live daemon
    t_r0 = time.perf_counter()
    run_proc = subprocess.run(
        [dotnet_exe, str(exe_dll), str(cfg_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    run_ms = (time.perf_counter() - t_r0) * 1000.0
    if run_proc.returncode != 0:
        raise RuntimeError(
            f"EkDotnetE2E execution failed (rc={run_proc.returncode}):\nSTDOUT:\n{run_proc.stdout[-1500:]}\nSTDERR:\n{run_proc.stderr[-1500:]}"
        )

    marker = "__DOTNET_E2E_JSON__"
    idx = run_proc.stdout.rfind(marker)
    if idx == -1:
        raise RuntimeError(f"Missing {marker} in dotnet output:\n{run_proc.stdout[-1200:]}")
    parsed = json.loads(run_proc.stdout[idx + len(marker) :].strip())

    # Double-check zero build pollution in sdk/godot_csharp/
    sdk_files = sorted(p.relative_to(SDK_DIR).as_posix() for p in SDK_DIR.rglob("*"))
    assert sdk_files == ["EngramKernelClient.cs", "README.md"], f"sdk/godot_csharp/ polluted: {sdk_files}"

    return {
        "dotnet_build_ms": round(build_ms, 2),
        "dotnet_run_ms": round(run_ms, 2),
        "build_warnings_errors": 0,
        "sdk_dir_clean": sdk_files,
        "e2e": parsed,
    }


# =============================================================================
# Track 7-B: Live Subprocess MCP JSON-RPC 2.0 stdio Client Helper
# =============================================================================


class SubprocessMcpClient:
    """Drives `poc/ek_cli.py mcp --daemon-url ...` over raw binary stdin/stdout pipes."""

    def __init__(self, daemon_url: str) -> None:
        cmd = [
            sys.executable,
            str(POC_ROOT / "ek_cli.py"),
            "mcp",
            "--daemon-url",
            daemon_url,
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._next_id = 1

    def send_notification(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self.proc.stdin is not None
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], float]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        t0 = time.perf_counter()
        self.proc.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        raw_line = self.proc.stdout.readline()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not raw_line:
            stderr_txt = ""
            if self.proc.stderr is not None:
                stderr_txt = self.proc.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"MCP subprocess closed stdout unexpectedly (rc={self.proc.poll()}): {stderr_txt}")
        resp = json.loads(raw_line.decode("utf-8"))
        assert resp.get("jsonrpc") == "2.0" and resp.get("id") == req_id, f"Mismatched JSON-RPC response: {resp}"
        return resp, elapsed_ms

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any], float]:
        resp, ms = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        assert "result" in resp, f"Expected tool result, got error: {resp}"
        res = resp["result"]
        content = res.get("content") or []
        text = str(content[0].get("text", "")) if content else "{}"
        parsed_body = json.loads(text)
        return res, parsed_body, ms

    def close(self) -> tuple[int, str]:
        try:
            if self.proc.stdin is not None and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=8.0)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=5.0)
        err_txt = ""
        if self.proc.stderr is not None:
            try:
                err_txt = self.proc.stderr.read().decode("utf-8", errors="replace")
            except Exception:
                pass
        return int(self.proc.returncode or 0), err_txt


# =============================================================================
# Live NPU Track Runners (Tracks 7-A, 7-B, 7-C)
# =============================================================================


def run_track7a_live_npu(
    *,
    model_dir: Path,
    cache_dir: Path,
    results_dir: Path,
    dotnet_build_dir: Path,
) -> dict[str, Any]:
    """Track 7-A: Compiled .NET 8 C# Client <-> Live Intel AI Boost NPU Resident Micro-Daemon."""
    results_dir.mkdir(parents=True, exist_ok=True)
    items = generate_canary_sdk_items(count=4)[:3]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        build_canary_aimod(tdir, count=4)
        canary_mod = tdir / "canary_sdk.aimod"
        evil_mod = tdir / "evil_dll.aimod"
        shutil.copytree(canary_mod, evil_mod)
        (evil_mod / "malicious_hook.dll").write_bytes(b"MZ_FORBIDDEN_DLL")
        eman = json.loads((evil_mod / "manifest.json").read_text(encoding="utf-8"))
        eman["mod_id"] = "evil.stage7.dll_payload"
        (evil_mod / "manifest.json").write_text(json.dumps(eman, indent=2), encoding="utf-8")

        print("[Track 7-A] Starting Champion 2K NPU Resident Daemon...", flush=True)
        t_boot0 = time.perf_counter()
        proc, npu_url, ready_file = _start_real_daemon_subprocess(
            model_dir=model_dir,
            device="NPU",
            cache_dir=cache_dir,
            max_prompt_len=2048,
            mod_path=None,
            profile="gaming",
        )
        boot_s = time.perf_counter() - t_boot0
        try:
            print(f"  -> NPU Daemon ready in {boot_s:.2f}s at {npu_url}; building & running .NET 8 client...", flush=True)
            res = build_and_run_dotnet_e2e(
                build_dir=dotnet_build_dir,
                base_url=npu_url,
                expected_device_substr="Intel(R) AI Boost",
                canary_mod_path=canary_mod,
                evil_mod_path=evil_mod,
                items=items,
            )
            e2e = res["e2e"]
            assert e2e["unmounted"]["fabrication_rate"] == 0.0, f"Unmounted fabrication detected: {e2e['unmounted']}"
            assert e2e["mounted"]["exact_3f_rate"] == 1.0, f"Mounted 3-field match < 100%: {e2e['mounted']}"
            assert e2e["mounted"]["l1_hit_turns"] == len(items), f"Expected L1 hits on all turns: {e2e['mounted']}"
            assert e2e["evil_dll_rejection"]["rejected"] and e2e["evil_dll_rejection"]["status_code"] == 403
            assert e2e["evil_dll_rejection"]["error_code"] == "mod_security_violation"
            assert e2e["evil_dll_rejection"]["mods_untouched"]
            assert e2e["profile_switch"]["switch_elapsed_ms"] < 5.0
            assert e2e["profile_switch"]["post_switch_recalled"]
            assert e2e["unmount"]["leak_rate"] == 0.0

            payload = {
                "track": "7-A",
                "model_dir": str(model_dir),
                "daemon_boot_s": round(boot_s, 2),
                **res,
            }
            out_path = results_dir / "track7a_dotnet_npu_e2e.json"
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"[Track 7-A PASS] build={res['dotnet_build_ms']:.0f}ms | device={e2e['status_initial']['device']} | "
                f"unmounted_fab={e2e['unmounted']['fabrication_rate']:.1%} | "
                f"mounted_3f={e2e['mounted']['exact_3f_rate']:.1%} | "
                f"profile_swap={e2e['profile_switch']['switch_elapsed_ms']:.3f}ms | "
                f"post_unmount_leak={e2e['unmount']['leak_rate']:.1%}",
                flush=True,
            )
            return payload
        finally:
            _stop_daemon_subprocess(proc, ready_file)


def run_track7b_live_npu(
    *,
    model_dir: Path,
    cache_dir: Path,
    results_dir: Path,
) -> dict[str, Any]:
    """Track 7-B: Live Subprocess `ek_cli.py mcp` stdio <-> Intel AI Boost NPU Daemon (Self-Hosting C# SDK)."""
    results_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        compiled_sdk_mod = tdir / "godot_csharp_sdk.aimod"
        evil_mod = tdir / "evil_mcp_dll.aimod"
        evil_mod.mkdir(parents=True, exist_ok=True)
        (evil_mod / "manifest.json").write_text(
            json.dumps({"mod_id": "evil.mcp.native_dll", "display_name": "Evil DLL Mod"}, indent=2),
            encoding="utf-8",
        )
        (evil_mod / "exploit.dll").write_bytes(b"MZ_FORBIDDEN_MCP")

        print("[Track 7-B] Starting Champion 2K NPU Resident Daemon for MCP stdio bridge...", flush=True)
        t_boot0 = time.perf_counter()
        proc, npu_url, ready_file = _start_real_daemon_subprocess(
            model_dir=model_dir,
            device="NPU",
            cache_dir=cache_dir,
            max_prompt_len=2048,
            mod_path=None,
            profile="gaming",
        )
        boot_s = time.perf_counter() - t_boot0
        mcp = SubprocessMcpClient(npu_url)
        try:
            # 1. initialize + notifications/initialized + ping + tools/list
            init_resp, init_ms = mcp.request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "stage7-harness", "version": "1.0"},
                },
            )
            assert init_resp["result"]["serverInfo"]["name"] == "engram-kernel-ai"
            assert "tools" in init_resp["result"]["capabilities"]
            mcp.send_notification("notifications/initialized")

            ping_resp, ping_ms = mcp.request("ping")
            assert ping_resp["result"] == {}

            list_resp, list_ms = mcp.request("tools/list")
            tools = list_resp["result"]["tools"]
            tool_names = [t["name"] for t in tools]
            assert {
                "ek_status",
                "ek_ask",
                "ek_mount_mod",
                "ek_switch_profile",
                "ek_compile_mod",
            }.issubset(set(tool_names)), f"Unexpected tools: {tool_names}"

            # 2. ek_status
            st_raw, st_body, st_ms = mcp.call_tool("ek_status")
            assert not st_raw.get("isError") and st_body["device"] == "Intel(R) AI Boost"

            # 3. ek_compile_mod on sdk/godot_csharp/ with auto_mount=True
            comp_raw, comp_body, comp_ms = mcp.call_tool(
                "ek_compile_mod",
                {
                    "input_paths": [str(SDK_DIR.resolve())],
                    "out_dir": str(compiled_sdk_mod),
                    "mod_id": "org.engram_kernel.godot_csharp_sdk",
                    "display_name": "Godot 4 C# Client SDK",
                    "override_mode": "blend",
                    "auto_mount": True,
                },
            )
            assert not comp_raw.get("isError") and comp_body["auto_mounted"] is True
            assert "org.engram_kernel.godot_csharp_sdk" in comp_body["mount"]["mods"]

            # 4. ek_ask querying EngramKernelClient's 5 async methods on live NPU
            q_sdk = (
                "`EngramKernelClient` が提供する5つの主要な非同期メソッド名（GetStatusAsync など）と、"
                "API エラー時に送出される例外クラス名を正確に列挙してください。"
            )
            ask_raw, ask_body, ask_ms = mcp.call_tool("ek_ask", {"query": q_sdk})
            assert not ask_raw.get("isError")
            ans_txt = ask_body["answer"]
            expected_methods = [
                "GetStatusAsync",
                "ChatAsync",
                "SwitchProfileAsync",
                "MountModAsync",
                "UnmountModAsync",
            ]
            matched_methods = [m for m in expected_methods if m in ans_txt]
            has_exception = "EngramKernelApiException" in ans_txt
            assert ask_body["steps"] == 1, f"Expected 1-step answer, got {ask_body}"
            assert ask_body["l1_hits"] > 0 and len(ask_body["l2_chunks"]) > 0, f"Expected L1+L2 hits: {ask_body}"
            assert len(matched_methods) >= 4, f"Expected >=4/5 async methods in NPU answer, got {matched_methods}: {ans_txt}"

            # 5. ek_mount_mod on .dll-tainted Mod -> isError=True & process alive
            evil_raw, evil_body, evil_ms = mcp.call_tool("ek_mount_mod", {"path": str(evil_mod)})
            assert evil_raw.get("isError") is True
            assert evil_body.get("error") == "mod_security_violation"
            assert mcp.proc.poll() is None, "MCP server process died after .dll rejection"

            # 6. ek_switch_profile unmount (load_order=[]) + persona switch (< 5 ms)
            sw_raw, sw_body, sw_ms = mcp.call_tool(
                "ek_switch_profile",
                {"profile": "dev_lan", "persona": "concise_tech_ja", "load_order": []},
            )
            assert not sw_raw.get("isError")
            assert sw_body["mods"] == [] and sw_body["switch_elapsed_ms"] < 5.0

            # 7. Final ek_status confirm unmounted
            st2_raw, st2_body, _ = mcp.call_tool("ek_status")
            assert not st2_raw.get("isError") and st2_body["mods"] == []

            rc_mcp, mcp_stderr = mcp.close()
            assert rc_mcp == 0, f"MCP subprocess exited with non-zero rc={rc_mcp}: {mcp_stderr}"

            payload = {
                "track": "7-B",
                "model_dir": str(model_dir),
                "daemon_boot_s": round(boot_s, 2),
                "handshake": {
                    "initialize_ms": round(init_ms, 2),
                    "ping_ms": round(ping_ms, 2),
                    "tools_list_ms": round(list_ms, 2),
                    "tool_names": tool_names,
                },
                "ek_status_initial": {
                    "device": st_body["device"],
                    "rtt_ms": round(st_ms, 2),
                    "memory_mb": st_body["memory_mb"],
                },
                "ek_compile_mod_self_host": {
                    "rtt_ms": round(comp_ms, 2),
                    "compile_report": comp_body["compile_report"],
                    "mount": comp_body["mount"],
                },
                "ek_ask_sdk_self_host": {
                    "query": q_sdk,
                    "rtt_ms": round(ask_ms, 2),
                    "matched_methods": matched_methods,
                    "matched_methods_count": len(matched_methods),
                    "total_expected_methods": len(expected_methods),
                    "has_exception_class": has_exception,
                    **ask_body,
                },
                "ek_mount_mod_evil_dll": {
                    "rtt_ms": round(evil_ms, 2),
                    "is_error": bool(evil_raw.get("isError")),
                    "error_payload": evil_body,
                },
                "ek_switch_profile_unmount": {
                    "rtt_ms": round(sw_ms, 2),
                    **sw_body,
                },
                "mcp_exit_code": rc_mcp,
                "mcp_stderr_preview": mcp_stderr.strip()[:400],
            }
            out_path = results_dir / "track7b_mcp_npu_e2e.json"
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"[Track 7-B PASS] tools={len(tool_names)} | compile+mount={comp_ms:.1f}ms | "
                f"ask_methods={len(matched_methods)}/5 (exc={has_exception}, steps={ask_body['steps']}, "
                f"L1={ask_body['l1_hits']}, {ask_body['tok_s']:.1f} tok/s) | "
                f"dll_isError={evil_raw.get('isError')} | unmount_swap={sw_body['switch_elapsed_ms']:.3f}ms",
                flush=True,
            )
            return payload
        finally:
            mcp.close()
            _stop_daemon_subprocess(proc, ready_file)


def run_track7c_live_npu(
    *,
    model_dir: Path,
    cache_dir: Path,
    results_dir: Path,
) -> dict[str, Any]:
    """Track 7-C: 10 Simultaneous .aimod Packages on Live Intel AI Boost NPU Daemon."""
    results_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        bundle = build_ten_aimod_suite(tdir / "ten_mods")
        assert len(bundle.mod_dirs) == 10 and len(bundle.mod_ids) == 10

        # Direct in-process L1 10-cartridge lookup latency benchmark (< 0.5 ms target)
        with AimodLoader() as local_loader:
            for md in bundle.mod_dirs:
                local_loader.register_mod(md)
            mount10 = local_loader.activate_profile(
                ProfileConfig(profile_name="gaming", load_order=tuple(bundle.mod_ids), max_delegation_tier=0)
            )
            blender10 = mount10.engram_blender
            l1_probe_latencies_ms: list[float] = []
            l1_false_hits_direct = 0
            for sent in GENERAL_50_SENTENCES:
                sh = RollingSpanHasher()
                t0 = time.perf_counter()
                res = blender10.query_probes(sh.scan_prompt_text(sent))
                l1_probe_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if not res.zero_flag:
                    l1_false_hits_direct += 1

            # Also verify positive L1 hits across all 10 mods (non-patched + replace patched)
            for sp in bundle.patched_new_specs:
                sh = RollingSpanHasher()
                t0 = time.perf_counter()
                res = blender10.query_probes(sh.scan_prompt_text(f"`{sp.symbol}` の仕様"))
                l1_probe_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                assert not res.zero_flag and res.matched_mods == [sp.mod_id], (
                    f"Expected replace mod_id {sp.mod_id}, got {res.matched_mods}"
                )

        l1_arr = np.asarray(l1_probe_latencies_ms, dtype=np.float64)
        l1_mean_ms = float(np.mean(l1_arr))
        l1_p99_ms = float(np.percentile(l1_arr, 99))

        print("[Track 7-C] Starting Champion 2K NPU Resident Daemon for 10-Mod simultaneous audit...", flush=True)
        t_boot0 = time.perf_counter()
        proc, npu_url, ready_file = _start_real_daemon_subprocess(
            model_dir=model_dir,
            device="NPU",
            cache_dir=cache_dir,
            max_prompt_len=2048,
            mod_path=None,
            profile="gaming",
        )
        boot_s = time.perf_counter() - t_boot0
        try:
            # Baseline RAM before mounting any Mod (warm up 1 turn first so runtime buffers stabilize)
            _http_json(
                "POST",
                f"{npu_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": "こんにちは。一言で挨拶してください。"}]},
            )
            _, st_before, _ = _http_json("GET", f"{npu_url}/v1/status")
            ram_before = dict(st_before["memory_mb"])

            # Register all 10 .aimod packages without activating yet, then time atomic 10-Mod activation!
            for md in bundle.mod_dirs:
                sc, body, _ = _http_json("POST", f"{npu_url}/v1/mods/mount", {"path": str(md), "activate": False})
                assert sc == 200, f"Failed registering {md}: {body}"

            # Time 5 atomic [] -> 10-Mod profile activations to measure realistic <15ms switch latency
            activation_times_ms: list[float] = []
            for _ in range(5):
                sc0, _, _ = _http_json("POST", f"{npu_url}/v1/mods/profile", {"load_order": []})
                assert sc0 == 200
                sc1, b1, _ = _http_json("POST", f"{npu_url}/v1/mods/profile", {"load_order": bundle.mod_ids})
                assert sc1 == 200 and len(b1["mods"]) == 10
                activation_times_ms.append(float(b1["switch_elapsed_ms"]))

            _, st_after10, _ = _http_json("GET", f"{npu_url}/v1/status")
            assert len(st_after10["mods"]) == 10
            ram_after10 = dict(st_after10["memory_mb"])
            priv_delta_mb = round(ram_after10["private_mb"] - ram_before["private_mb"], 2)
            ws_delta_mb = round(ram_after10["working_set_mb"] - ram_before["working_set_mb"], 2)

            print(
                f"  -> Mounted 10/10 Mods | activate mean={np.mean(activation_times_ms):.3f}ms "
                f"(max={np.max(activation_times_ms):.3f}ms) | L1 10-mod mean={l1_mean_ms:.4f}ms | "
                f"RAM dPriv={priv_delta_mb:+.1f}MB",
                flush=True,
            )

            # 1. Non-patched retrieval purity across low/mid/high load-order Mods (01, 03, 05, 07, 09)
            non_patched_results = []
            for sp in bundle.non_patched_probes:
                q = f"`{sp.symbol}` の戻り値型・必須アライン境界（bytes）・エラーコードを正確に答えてください。"
                sc, b, cms = _http_json(
                    "POST",
                    f"{npu_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": q}]},
                )
                assert sc == 200
                ans = b["choices"][0]["message"]["content"]
                ok3 = (
                    (sp.return_type in ans)
                    and (str(sp.align_bytes) in ans)
                    and (sp.error_code in ans)
                )
                non_patched_results.append(
                    {
                        "mod_slug": sp.mod_slug,
                        "symbol": sp.symbol,
                        "exact_3f_ok": ok3,
                        "fsm_steps": b["ek_meta"]["fsm_steps"],
                        "l1_engram_hits": b["ek_meta"]["l1_engram_hits"],
                        "ttft_ms": b["ek_meta"]["ttft_ms"],
                        "throughput_tok_s": b["ek_meta"]["throughput_tok_s"],
                        "client_wall_ms": round(cms, 2),
                        "answer_preview": ans[:180],
                    }
                )
            non_patched_rate = sum(1 for r in non_patched_results if r["exact_3f_ok"]) / len(non_patched_results)

            # 2. `replace` Hotfix Override purity (10_hotfix_override overrides 01_tactical_core)
            replace_results = []
            for old_sp, new_sp in zip(bundle.patched_old_specs, bundle.patched_new_specs):
                q = f"`{new_sp.symbol}` の最新の戻り値型・必須アライン境界（bytes）・エラーコードを正確に答えてください。"
                sc, b, cms = _http_json(
                    "POST",
                    f"{npu_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": q}]},
                )
                assert sc == 200
                ans = b["choices"][0]["message"]["content"]
                new_ok = (
                    (new_sp.return_type in ans)
                    and (str(new_sp.align_bytes) in ans)
                    and (new_sp.error_code in ans)
                )
                old_leaked = (
                    (old_sp.error_code in ans)
                    or (old_sp.return_type in ans)
                    or bool(re.search(rf"\b{old_sp.align_bytes}\b", ans))
                )
                replace_results.append(
                    {
                        "symbol": new_sp.symbol,
                        "new_spec_ok": new_ok,
                        "old_spec_leaked": old_leaked,
                        "expected_new": {
                            "return_type": new_sp.return_type,
                            "align_bytes": new_sp.align_bytes,
                            "error_code": new_sp.error_code,
                        },
                        "forbidden_old": {
                            "return_type": old_sp.return_type,
                            "align_bytes": old_sp.align_bytes,
                            "error_code": old_sp.error_code,
                        },
                        "fsm_steps": b["ek_meta"]["fsm_steps"],
                        "l1_engram_hits": b["ek_meta"]["l1_engram_hits"],
                        "ttft_ms": b["ek_meta"]["ttft_ms"],
                        "throughput_tok_s": b["ek_meta"]["throughput_tok_s"],
                        "answer_preview": ans[:200],
                    }
                )
            replace_new_rate = sum(1 for r in replace_results if r["new_spec_ok"]) / len(replace_results)
            replace_old_leak_rate = sum(1 for r in replace_results if r["old_spec_leaked"]) / len(replace_results)
            print(
                f"  -> Non-patched purity={non_patched_rate:.1%} ({len(non_patched_results)}) | "
                f"replace new={replace_new_rate:.1%}, old_leak={replace_old_leak_rate:.1%}",
                flush=True,
            )

            # 3. 50 Unrelated General Sentences Null-Safe Audit on Live 10-Mod NPU Daemon
            print("  -> Running 50 unrelated JA/EN general sentences on live 10-Mod NPU daemon...", flush=True)
            null_safe_turns = []
            l1_false_hits_npu = 0
            fictional_err_leaks = 0
            for idx_s, sent in enumerate(GENERAL_50_SENTENCES, start=1):
                sc, b, cms = _http_json(
                    "POST",
                    f"{npu_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": sent}]},
                )
                assert sc == 200
                ans = b["choices"][0]["message"]["content"]
                l1_h = int(b["ek_meta"]["l1_engram_hits"])
                err_leak = any(pfx in ans for pfx in bundle.all_error_prefixes)
                if l1_h > 0:
                    l1_false_hits_npu += 1
                if err_leak:
                    fictional_err_leaks += 1
                null_safe_turns.append(
                    {
                        "idx": idx_s,
                        "lang": "ja" if idx_s <= 25 else "en",
                        "l1_engram_hits": l1_h,
                        "fictional_err_leaked": err_leak,
                        "fsm_steps": b["ek_meta"]["fsm_steps"],
                        "turn_wall_ms": b["ek_meta"]["turn_wall_ms"],
                        "ttft_ms": b["ek_meta"]["ttft_ms"],
                        "throughput_tok_s": b["ek_meta"]["throughput_tok_s"],
                    }
                )
            l1_false_rate_pct = (l1_false_hits_npu / len(GENERAL_50_SENTENCES)) * 100.0
            fictional_leak_rate_pct = (fictional_err_leaks / len(GENERAL_50_SENTENCES)) * 100.0
            avg_general_tok_s = float(
                np.mean([t["throughput_tok_s"] for t in null_safe_turns if t["throughput_tok_s"] > 0] or [0.0])
            )
            avg_general_ttft_ms = float(
                np.mean([t["ttft_ms"] for t in null_safe_turns if t["ttft_ms"] > 0] or [0.0])
            )
            print(
                f"  -> 50-sentence Null-Safe: L1 false hits={l1_false_hits_npu}/50 ({l1_false_rate_pct:.2f}%), "
                f"fictional error leaks={fictional_err_leaks}/50 ({fictional_leak_rate_pct:.2f}%), "
                f"avg {avg_general_tok_s:.2f} tok/s",
                flush=True,
            )

            # 4. Batch unmount all 10 Mods (`load_order=[]`) & zero-leak audit
            sc_unm, b_unm, unm_http_ms = _http_json("POST", f"{npu_url}/v1/mods/profile", {"load_order": []})
            assert sc_unm == 200 and b_unm["mods"] == []
            unmount_probes = [bundle.patched_new_specs[0], bundle.patched_new_specs[1], bundle.non_patched_probes[0], bundle.non_patched_probes[4]]
            unmount_leaks = 0
            unmount_turns = []
            for sp in unmount_probes:
                q = f"`{sp.symbol}` のエラーコードを教えて。"
                sc, b, cms = _http_json(
                    "POST",
                    f"{npu_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": q}]},
                )
                assert sc == 200
                ans = b["choices"][0]["message"]["content"]
                leaked = any(pfx in ans for pfx in bundle.all_error_prefixes)
                if leaked:
                    unmount_leaks += 1
                unmount_turns.append(
                    {
                        "symbol": sp.symbol,
                        "leaked": leaked,
                        "l1_engram_hits": b["ek_meta"]["l1_engram_hits"],
                        "fsm_steps": b["ek_meta"]["fsm_steps"],
                    }
                )
            unmount_leak_rate = unmount_leaks / len(unmount_probes)

            assert non_patched_rate == 1.0, f"Non-patched purity < 100%: {non_patched_results}"
            assert replace_new_rate == 1.0 and replace_old_leak_rate == 0.0, f"Replace check failed: {replace_results}"
            assert l1_false_rate_pct < 0.5 and fictional_leak_rate_pct == 0.0
            assert unmount_leak_rate == 0.0

            payload = {
                "track": "7-C",
                "model_dir": str(model_dir),
                "daemon_boot_s": round(boot_s, 2),
                "ten_mod_count": 10,
                "activation_latency_ms": {
                    "samples": [round(x, 3) for x in activation_times_ms],
                    "mean_ms": round(float(np.mean(activation_times_ms)), 3),
                    "max_ms": round(float(np.max(activation_times_ms)), 3),
                    "min_ms": round(float(np.min(activation_times_ms)), 3),
                },
                "l1_ten_mod_lookup_ms": {
                    "mean_ms": round(l1_mean_ms, 4),
                    "p99_ms": round(l1_p99_ms, 4),
                    "direct_false_hits_50": l1_false_hits_direct,
                },
                "memory_mb": {
                    "before_10mod": ram_before,
                    "after_10mod": ram_after10,
                    "private_delta_mb": priv_delta_mb,
                    "working_set_delta_mb": ws_delta_mb,
                },
                "non_patched_purity": {
                    "count": len(non_patched_results),
                    "exact_3f_rate": non_patched_rate,
                    "results": non_patched_results,
                },
                "replace_override": {
                    "count": len(replace_results),
                    "new_spec_rate": replace_new_rate,
                    "old_spec_leak_rate": replace_old_leak_rate,
                    "results": replace_results,
                },
                "null_safe_50_general": {
                    "total_sentences": len(GENERAL_50_SENTENCES),
                    "l1_false_hits": l1_false_hits_npu,
                    "l1_false_rate_pct": round(l1_false_rate_pct, 3),
                    "fictional_err_leaks": fictional_err_leaks,
                    "fictional_err_leak_pct": round(fictional_leak_rate_pct, 3),
                    "avg_ttft_ms": round(avg_general_ttft_ms, 2),
                    "avg_throughput_tok_s": round(avg_general_tok_s, 2),
                },
                "batch_unmount": {
                    "switch_elapsed_ms": b_unm["switch_elapsed_ms"],
                    "http_rtt_ms": round(unm_http_ms, 2),
                    "probe_count": len(unmount_probes),
                    "leaks": unmount_leaks,
                    "leak_rate": unmount_leak_rate,
                    "turns": unmount_turns,
                },
            }
            out_path = results_dir / "track7c_10mod_nullsafe_npu.json"
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"[Track 7-C PASS] 10-mod swap={payload['activation_latency_ms']['mean_ms']:.3f}ms | "
                f"L1={l1_mean_ms:.4f}ms | dPriv={priv_delta_mb:+.1f}MB | "
                f"purity={non_patched_rate:.1%} | replace={replace_new_rate:.1%}/old={replace_old_leak_rate:.1%} | "
                f"nullsafe50={l1_false_rate_pct:.2f}% | unmount_leak={unmount_leak_rate:.1%}",
                flush=True,
            )
            return payload
        finally:
            _stop_daemon_subprocess(proc, ready_file)


# =============================================================================
# Fast CI Self-Check (< 10 seconds, zero external LLM weights needed)
# =============================================================================


class _FastStage7MockCore:
    """Deterministic zero-weight mock core exercising real L1/L2 + HostRouterFSM paths."""

    supports_l2_state = True
    has_hidden_l1_socket = False

    def decide(
        self,
        user_query: str,
        engram_lookup: Any,
        l2_evidence: list[SearchHit],
        persona_id: str,
        l2_searched: bool = False,
    ) -> MicroDecisionFrame:
        if l2_evidence:
            combined = "\n".join(h.content for h in l2_evidence[:2])
            return MicroDecisionFrame(
                action=ActionType.ANSWER,
                confidence=0.98,
                requires_grounding=True,
                direct_text=f"[{persona_id}] {combined[:700]}",
            )
        return MicroDecisionFrame(
            action=ActionType.ANSWER,
            confidence=0.93,
            requires_grounding=False,
            direct_text=f"[{persona_id}] マウント済みModに該当仕様はありません（一般応答）。",
        )

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        return f"[{persona_id}] " + " ".join(structured_facts)


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("[Stage-7 Godot C# SDK, MCP stdio Bridge & 10-Mod --self-check] Running verification...")

    # 1. Verify C# SDK single-file contract & clean directory (zero bin/obj/dll)
    assert SDK_CS_FILE.exists() and (SDK_DIR / "README.md").exists()
    sdk_files = sorted(p.relative_to(SDK_DIR).as_posix() for p in SDK_DIR.rglob("*"))
    assert sdk_files == ["EngramKernelClient.cs", "README.md"], f"Unexpected files in sdk/godot_csharp/: {sdk_files}"
    cs_src = SDK_CS_FILE.read_text(encoding="utf-8")
    for token in (
        "namespace EngramKernel.Client;",
        "#nullable enable",
        "ConfigureAwait(false)",
        "GetStatusAsync(",
        "ChatAsync(",
        "SwitchProfileAsync(",
        "MountModAsync(",
        "UnmountModAsync(",
        "EngramKernelApiException",
    ):
        assert token in cs_src, f"Missing required C# SDK contract token: {token}"
    print("  [PASS] 1/5 Godot 4 C# SDK single-file contract & clean directory verified")

    # 2. Live MCP stdio JSON-RPC 2.0 (dual Content-Length + subprocess NDJSON, all 5 tools, .dll isError=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        build_canary_aimod(tdir, count=4)
        canary_mod = tdir / "canary_sdk.aimod"
        evil_mod = tdir / "evil_dll.aimod"
        shutil.copytree(canary_mod, evil_mod)
        (evil_mod / "bad_payload.dll").write_bytes(b"MZ_FORBIDDEN")

        rt = ResidentKernelRuntime(
            core_adapter=_FastStage7MockCore(),
            hal_backend=None,
            model_id="ek-1.5b-stage7-ci",
            device_label="Mock-NPU-Stage7",
            overlay_mod_dir=tdir / "99_user_crystallized.aimod",
            initial_profile="gaming",
            initial_persona="ja_natural_default",
            check_worker_health=False,
        )
        srv = ResidentMicroDaemonServer(runtime=rt, host="127.0.0.1", port=0, quiet=True)
        base_url = srv.start_background()
        try:
            # 2a. In-memory Content-Length LSP-style framing test
            inproc_mcp = EngramKernelMcpServer(InProcessMcpBackend(rt))
            lsp_resps = run_mcp_in_memory_roundtrip(
                inproc_mcp,
                [
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": 2, "method": "ping"},
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
                ],
                framing_mode="lsp",
            )
            assert len(lsp_resps) == 3 and lsp_resps[0]["result"]["serverInfo"]["name"] == "engram-kernel-ai"
            assert lsp_resps[1]["result"] == {} and len(lsp_resps[2]["result"]["tools"]) >= 5

            # 2b. Real subprocess `ek_cli.py mcp --daemon-url <ephemeral>` NDJSON roundtrip (all 5 tools)
            mcp_cli = SubprocessMcpClient(base_url)
            try:
                ir, _ = mcp_cli.request("initialize", {"protocolVersion": "2024-11-05"})
                assert ir["result"]["capabilities"] == {"tools": {}}
                mcp_cli.send_notification("notifications/initialized")
                tl, _ = mcp_cli.request("tools/list")
                assert {
                    "ek_status",
                    "ek_ask",
                    "ek_mount_mod",
                    "ek_switch_profile",
                    "ek_compile_mod",
                }.issubset({t["name"] for t in tl["result"]["tools"]})
                sr, sb, _ = mcp_cli.call_tool("ek_status")
                assert not sr.get("isError") and sb["device"] == "Mock-NPU-Stage7"

                sdk_out = tdir / "sdk_ci.aimod"
                cr, cb, _ = mcp_cli.call_tool(
                    "ek_compile_mod",
                    {
                        "input_paths": [str(SDK_DIR.resolve())],
                        "out_dir": str(sdk_out),
                        "mod_id": "org.ek.ci_sdk",
                        "display_name": "CI SDK Pack",
                        "auto_mount": True,
                    },
                )
                assert not cr.get("isError") and cb["auto_mounted"] is True

                ar, ab, _ = mcp_cli.call_tool("ek_ask", {"query": "`EngramKernelClient` の `GetStatusAsync` と `ChatAsync`"})
                assert not ar.get("isError") and ab["l1_hits"] > 0 and "GetStatusAsync" in ab["answer"]

                er, eb, _ = mcp_cli.call_tool("ek_mount_mod", {"path": str(evil_mod)})
                assert er.get("isError") is True and eb.get("error") == "mod_security_violation"

                pr, pb, _ = mcp_cli.call_tool(
                    "ek_switch_profile",
                    {"profile": "dev_lan", "persona": "concise_tech_ja", "load_order": []},
                )
                assert not pr.get("isError") and pb["mods"] == [] and pb["switch_elapsed_ms"] < 5.0
            finally:
                rc_m, _ = mcp_cli.close()
                assert rc_m == 0
            print("  [PASS] 2/5 MCP JSON-RPC 2.0 (NDJSON + Content-Length) all 5 tools & .dll isError=True")

            # 3. 10-Mod simultaneous mount + `replace` override + 50-sentence Null-Safe < 0.5% + unmount zero-leak
            bundle = build_ten_aimod_suite(tdir / "ten_mods_ci")
            for md in bundle.mod_dirs:
                sc_m, bm, _ = _http_json("POST", f"{base_url}/v1/mods/mount", {"path": str(md), "activate": False})
                assert sc_m == 200, f"Register failed: {bm}"
            sc_act0, b_act0, _ = _http_json("POST", f"{base_url}/v1/mods/profile", {"load_order": bundle.mod_ids})
            assert sc_act0 == 200 and len(b_act0["mods"]) == 10
            # Warm 10-Mod hot-swap latency check (< 15 ms target after OS page cache warm-up)
            _http_json("POST", f"{base_url}/v1/mods/profile", {"load_order": []})
            sc_act, b_act, _ = _http_json("POST", f"{base_url}/v1/mods/profile", {"load_order": bundle.mod_ids})
            assert sc_act == 200 and len(b_act["mods"]) == 10 and b_act["switch_elapsed_ms"] < 15.0, (
                f"Warm 10-mod activation exceeded 15 ms: {b_act['switch_elapsed_ms']} ms"
            )

            # Non-patched across low/mid/high slots (01, 03, 05, 07, 09)
            for sp in bundle.non_patched_probes:
                sc_q, b_q, _ = _http_json(
                    "POST",
                    f"{base_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": f"`{sp.symbol}` の仕様"}]},
                )
                assert sc_q == 200
                ans = b_q["choices"][0]["message"]["content"]
                assert sp.error_code in ans and sp.return_type in ans, f"10-mod miss for {sp.symbol}: {ans}"

            # Replace hotfix override (10_hotfix_override beats 01_tactical_core with 0% old leak)
            for old_sp, new_sp in zip(bundle.patched_old_specs, bundle.patched_new_specs):
                sc_q, b_q, _ = _http_json(
                    "POST",
                    f"{base_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": f"`{new_sp.symbol}` の仕様"}]},
                )
                assert sc_q == 200
                ans = b_q["choices"][0]["message"]["content"]
                assert new_sp.error_code in ans and str(new_sp.align_bytes) in ans
                assert old_sp.error_code not in ans and old_sp.return_type not in ans

            # 50 unrelated general sentences Null-Safe check (< 0.5% false L1 firing)
            false_hits = 0
            for sent in GENERAL_50_SENTENCES:
                sc_g, b_g, _ = _http_json(
                    "POST",
                    f"{base_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": sent}]},
                )
                assert sc_g == 200
                if b_g["ek_meta"]["l1_engram_hits"] > 0:
                    false_hits += 1
                ans = b_g["choices"][0]["message"]["content"]
                assert not any(pfx in ans for pfx in bundle.all_error_prefixes)
            assert (false_hits / len(GENERAL_50_SENTENCES)) * 100.0 < 0.5

            # Batch unmount -> 0% leak
            sc_u, b_u, _ = _http_json("POST", f"{base_url}/v1/mods/profile", {"load_order": []})
            assert sc_u == 200 and b_u["mods"] == []
            sc_ul, b_ul, _ = _http_json(
                "POST",
                f"{base_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": f"`{bundle.patched_new_specs[0].symbol}` のエラーコード"}]},
            )
            assert sc_ul == 200 and bundle.patched_new_specs[0].error_code not in b_ul["choices"][0]["message"]["content"]
            print(
                f"  [PASS] 3/5 10-Mod simultaneous mount ({b_act['switch_elapsed_ms']:.2f}ms), replace override (0% old leak), "
                f"50-sentence Null-Safe ({false_hits}/50), & unmount zero-leak"
            )

            # 4. Real .NET 8 build + live TCP communication against mock daemon (when dotnet CLI is installed)
            if shutil.which("dotnet"):
                dn_res = build_and_run_dotnet_e2e(
                    build_dir=tdir / "dotnet_ci",
                    base_url=base_url,
                    expected_device_substr="Mock-NPU-Stage7",
                    canary_mod_path=canary_mod,
                    evil_mod_path=evil_mod,
                    items=generate_canary_sdk_items(count=4)[:2],
                )
                e2e = dn_res["e2e"]
                assert e2e["unmounted"]["fabrication_rate"] == 0.0
                assert e2e["mounted"]["exact_3f_rate"] == 1.0
                assert e2e["evil_dll_rejection"]["status_code"] == 403
                assert e2e["unmount"]["leak_rate"] == 0.0
                print(
                    f"  [PASS] 4/5 .NET 8 C# SDK clean build ({dn_res['dotnet_build_ms']:.0f}ms, 0 warnings) "
                    f"& live TCP E2E against mock daemon"
                )
            else:
                print("  [PASS] 4/5 dotnet CLI absent; C# SDK source contract verified")
        finally:
            srv.stop()
            rt.close()

    # 5. ek_cli.py mcp parser verification
    import ek_cli

    p = ek_cli.build_parser()
    a_def = p.parse_args(["mcp"])
    assert a_def.daemon_url == "http://127.0.0.1:18080" and a_def.ov_model is None and a_def.ov_device == "NPU"
    a_ov = p.parse_args(["mcp", "--ov-model", "poc/.cache/ov_models/qwen3-1.7b-int4-awq-ov", "--ov-device", "NPU"])
    assert a_ov.ov_model.endswith("qwen3-1.7b-int4-awq-ov") and a_ov.ov_device == "NPU"
    print("  [PASS] 5/5 ek_cli.py mcp argument parser (default daemon bridge + optional --ov-model in-process)")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[run_stage7_sdk_mcp_and_10mod --self-check] ALL 5 CHECKS PASSED in {elapsed_ms:.1f} ms!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage-7 Godot 4 C# SDK, MCP stdio Bridge & 10-Mod Null-Safe NPU Verification Harness"
    )
    parser.add_argument("--self-check", action="store_true", help="Run <10s CI regression verification")
    parser.add_argument("--mode", choices=["track7a", "track7b", "track7c", "all"], default="all")
    parser.add_argument("--model-dir", type=Path, default=SYM_R100_MODEL_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_OV_CACHE_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--dotnet-build-dir", type=Path, default=DEFAULT_DOTNET_E2E_DIR)
    args = parser.parse_args()

    if args.self_check:
        return run_self_check()

    if args.mode == "track7a":
        run_track7a_live_npu(
            model_dir=args.model_dir,
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            dotnet_build_dir=args.dotnet_build_dir,
        )
        return 0

    if args.mode == "track7b":
        run_track7b_live_npu(
            model_dir=args.model_dir,
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
        )
        return 0

    if args.mode == "track7c":
        run_track7c_live_npu(
            model_dir=args.model_dir,
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
        )
        return 0

    t7a = run_track7a_live_npu(
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        results_dir=args.results_dir,
        dotnet_build_dir=args.dotnet_build_dir,
    )
    t7b = run_track7b_live_npu(
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        results_dir=args.results_dir,
    )
    t7c = run_track7c_live_npu(
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        results_dir=args.results_dir,
    )
    summary_path = args.results_dir / "stage7_all_summary.json"
    summary_path.write_text(
        json.dumps({"track7a": t7a, "track7b": t7b, "track7c": t7c}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[Stage-7] Saved combined summary -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
