// engram-kernel-ai Godot 4 (.NET 8 / C# 12) Single-File Async Client SDK
// Zero external NuGet dependencies — relies strictly on System.Net.Http & System.Text.Json.
// Drop this file directly into any Godot 4 (.NET) or .NET 8 project.

#nullable enable

using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;

namespace EngramKernel.Client;

/// <summary>
/// Exception thrown when the resident engram-kernel-ai micro-daemon returns a non-success HTTP status
/// (for example, HTTP 403 with <c>ErrorCode == "mod_security_violation"</c>).
/// </summary>
public sealed class EngramKernelApiException : Exception
{
    /// <summary>Numeric HTTP status code returned by the daemon (e.g., 400, 403, 404, 500).</summary>
    public int StatusCode { get; }

    /// <summary>Structured daemon error code (e.g., <c>"mod_security_violation"</c>, <c>"bad_request"</c>).</summary>
    public string ErrorCode { get; }

    /// <summary>Raw HTTP response body, if available.</summary>
    public string? RawBody { get; }

    public EngramKernelApiException(
        int statusCode,
        string errorCode,
        string message,
        string? rawBody = null,
        Exception? innerException = null)
        : base($"engram-kernel-ai API error (HTTP {statusCode}, {errorCode}): {message}", innerException)
    {
        StatusCode = statusCode;
        ErrorCode = string.IsNullOrWhiteSpace(errorCode) ? "http_error" : errorCode;
        RawBody = rawBody;
    }
}

/// <summary>Structured snapshot returned by <c>GET /v1/status</c>.</summary>
public sealed record KernelStatusResponse(
    string Status,
    string ModelId,
    string EngineMode,
    string EngineName,
    string Device,
    double UptimeSeconds,
    string Profile,
    int MaxDelegationTier,
    string Persona,
    IReadOnlyList<string> AvailablePersonas,
    IReadOnlyList<string> Mods,
    IReadOnlyList<string> RegisteredMods,
    double LastHotSwapMs,
    double WorkingSetMb,
    double PrivateMb,
    double UssMb,
    int TotalTurns,
    int L1EngramHitTurns,
    int L1EngramHitsTotal,
    int L2ChunkHitTurns,
    int L2ChunksUsedTotal,
    int VerifiedL2CacheHits,
    int DelegatedTurns,
    double LastTurnWallMs,
    double LastTtftMs,
    double LastTpotMs,
    double LastThroughputTokS);

/// <summary>Structured response returned by <c>POST /v1/chat/completions</c> including <c>ek_meta</c>.</summary>
public sealed record KernelChatResponse(
    string Id,
    string Model,
    string Content,
    string FinishReason,
    string Action,
    int FsmSteps,
    int L1EngramHits,
    IReadOnlyList<string> L2ChunksUsed,
    bool UsedVerifiedL2Cache,
    string? DelegatedWorkerId,
    string? DirectArtifact,
    double TurnWallMs,
    double TtftMs,
    double TpotMs,
    double ThroughputTokS,
    int TokensGenerated,
    string Profile,
    string Persona,
    bool L2AutoPrefetched);

/// <summary>Result of a &lt;5 ms profile / persona / load-order hot-switch (<c>POST /v1/mods/profile</c>).</summary>
public sealed record ProfileSwitchResponse(
    string Status,
    string Profile,
    int MaxDelegationTier,
    string Persona,
    IReadOnlyList<string> Mods,
    double SwitchElapsedMs);

/// <summary>Result of dynamically mounting an <c>.aimod</c> package (<c>POST /v1/mods/mount</c>).</summary>
public sealed record ModMountResponse(
    string Status,
    string ModId,
    string DisplayName,
    bool Activated,
    IReadOnlyList<string> Mods,
    double SwitchElapsedMs);

/// <summary>Result of dynamically unmounting an <c>.aimod</c> package (<c>POST /v1/mods/unmount</c>).</summary>
public sealed record ModUnmountResponse(
    string Status,
    string UnmountedModId,
    IReadOnlyList<string> Mods,
    double SwitchElapsedMs);

/// <summary>
/// Non-blocking async HTTP client for the resident <c>engram-kernel-ai</c> NPU/GPU micro-daemon
/// (<c>ek_cli.py serve</c>). Safe to invoke from Godot 4 C# nodes without blocking the main render thread:
/// all internal awaits use <c>ConfigureAwait(false)</c>.
/// </summary>
public sealed class EngramKernelClient : IDisposable
{
    public const string DefaultBaseUrl = "http://127.0.0.1:18080";

    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    private readonly HttpClient _http;
    private readonly bool _ownsHttpClient;
    private readonly Uri _baseUri;
    private bool _disposed;

    /// <summary>
    /// Creates a new client targeting the resident micro-daemon at <paramref name="baseUrl"/>.
    /// </summary>
    /// <param name="baseUrl">Daemon base URL (defaults to <c>http://127.0.0.1:18080</c>).</param>
    /// <param name="httpClient">Optional caller-managed <see cref="HttpClient"/>.</param>
    /// <param name="timeout">Request timeout applied when this client creates its own <see cref="HttpClient"/>.</param>
    public EngramKernelClient(
        string baseUrl = DefaultBaseUrl,
        HttpClient? httpClient = null,
        TimeSpan? timeout = null)
    {
        if (string.IsNullOrWhiteSpace(baseUrl))
        {
            throw new ArgumentException("Base URL must not be empty.", nameof(baseUrl));
        }

        string normalized = baseUrl.TrimEnd('/') + "/";
        if (!Uri.TryCreate(normalized, UriKind.Absolute, out Uri? parsed) ||
            (parsed.Scheme != Uri.UriSchemeHttp && parsed.Scheme != Uri.UriSchemeHttps))
        {
            throw new ArgumentException($"Invalid HTTP/HTTPS daemon URL: '{baseUrl}'", nameof(baseUrl));
        }

        _baseUri = parsed;
        if (httpClient is not null)
        {
            _http = httpClient;
            _ownsHttpClient = false;
        }
        else
        {
            _http = new HttpClient
            {
                Timeout = timeout ?? TimeSpan.FromSeconds(120),
            };
            _ownsHttpClient = true;
        }
    }

    /// <summary>Normalized base URI of the target daemon.</summary>
    public Uri BaseUri => _baseUri;

    /// <summary>Queries <c>GET /v1/status</c> for device, active profile/mods, counters, and RAM telemetry.</summary>
    public async Task<KernelStatusResponse> GetStatusAsync(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        RawStatusDto dto = await SendJsonAsync<RawStatusDto>(HttpMethod.Get, "v1/status", payload: null, ct)
            .ConfigureAwait(false);

        return new KernelStatusResponse(
            Status: dto.Status ?? "unknown",
            ModelId: dto.ModelId ?? string.Empty,
            EngineMode: dto.EngineMode ?? string.Empty,
            EngineName: dto.EngineName ?? string.Empty,
            Device: dto.Device ?? string.Empty,
            UptimeSeconds: dto.UptimeS,
            Profile: dto.Profile ?? string.Empty,
            MaxDelegationTier: dto.MaxDelegationTier,
            Persona: dto.Persona ?? string.Empty,
            AvailablePersonas: dto.AvailablePersonas ?? Array.Empty<string>(),
            Mods: dto.Mods ?? Array.Empty<string>(),
            RegisteredMods: dto.RegisteredMods ?? Array.Empty<string>(),
            LastHotSwapMs: dto.LastHotSwapMs,
            WorkingSetMb: dto.MemoryMb?.WorkingSetMb ?? 0.0,
            PrivateMb: dto.MemoryMb?.PrivateMb ?? 0.0,
            UssMb: dto.MemoryMb?.UssMb ?? 0.0,
            TotalTurns: dto.Stats?.TotalTurns ?? 0,
            L1EngramHitTurns: dto.Stats?.L1EngramHitTurns ?? 0,
            L1EngramHitsTotal: dto.Stats?.L1EngramHitsTotal ?? 0,
            L2ChunkHitTurns: dto.Stats?.L2ChunkHitTurns ?? 0,
            L2ChunksUsedTotal: dto.Stats?.L2ChunksUsedTotal ?? 0,
            VerifiedL2CacheHits: dto.Stats?.VerifiedL2CacheHits ?? 0,
            DelegatedTurns: dto.Stats?.DelegatedTurns ?? 0,
            LastTurnWallMs: dto.Stats?.LastTurnWallMs ?? 0.0,
            LastTtftMs: dto.Stats?.LastTtftMs ?? 0.0,
            LastTpotMs: dto.Stats?.LastTpotMs ?? 0.0,
            LastThroughputTokS: dto.Stats?.LastThroughputTokS ?? 0.0);
    }

    /// <summary>
    /// Sends a chat turn to <c>POST /v1/chat/completions</c> and returns both assistant content and structured <c>ek_meta</c>.
    /// </summary>
    public async Task<KernelChatResponse> ChatAsync(
        string userPrompt,
        string? persona = null,
        string? profile = null,
        string? systemPrompt = null,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(userPrompt))
        {
            throw new ArgumentException("User prompt must not be empty.", nameof(userPrompt));
        }

        var messages = new List<RawChatMessageDto>(2);
        if (!string.IsNullOrWhiteSpace(systemPrompt))
        {
            messages.Add(new RawChatMessageDto { Role = "system", Content = systemPrompt });
        }
        messages.Add(new RawChatMessageDto { Role = "user", Content = userPrompt });

        var requestBody = new RawChatRequestDto
        {
            Messages = messages,
            Persona = string.IsNullOrWhiteSpace(persona) ? null : persona,
            Profile = string.IsNullOrWhiteSpace(profile) ? null : profile,
        };

        RawChatResponseDto dto = await SendJsonAsync<RawChatResponseDto>(
                HttpMethod.Post,
                "v1/chat/completions",
                requestBody,
                ct)
            .ConfigureAwait(false);

        RawChatChoiceDto? firstChoice = dto.Choices is { Count: > 0 } ? dto.Choices[0] : null;
        RawEkMetaDto? meta = dto.EkMeta;

        return new KernelChatResponse(
            Id: dto.Id ?? string.Empty,
            Model: dto.Model ?? string.Empty,
            Content: firstChoice?.Message?.Content ?? string.Empty,
            FinishReason: firstChoice?.FinishReason ?? string.Empty,
            Action: meta?.Action ?? string.Empty,
            FsmSteps: meta?.FsmSteps ?? 0,
            L1EngramHits: meta?.L1EngramHits ?? 0,
            L2ChunksUsed: meta?.L2ChunksUsed ?? Array.Empty<string>(),
            UsedVerifiedL2Cache: meta?.UsedVerifiedL2Cache ?? false,
            DelegatedWorkerId: meta?.DelegatedWorkerId,
            DirectArtifact: meta?.DirectArtifact,
            TurnWallMs: meta?.TurnWallMs ?? 0.0,
            TtftMs: meta?.TtftMs ?? 0.0,
            TpotMs: meta?.TpotMs ?? 0.0,
            ThroughputTokS: meta?.ThroughputTokS ?? 0.0,
            TokensGenerated: meta?.TokensGenerated ?? 0,
            Profile: meta?.Profile ?? string.Empty,
            Persona: meta?.Persona ?? string.Empty,
            L2AutoPrefetched: meta?.L2AutoPrefetched ?? false);
    }

    /// <summary>
    /// Atomically hot-switches active profile, persona, and/or mod load order in &lt;5 ms (<c>POST /v1/mods/profile</c>).
    /// Pass an empty list for <paramref name="loadOrder"/> to unmount all active mods while keeping them registered.
    /// </summary>
    public async Task<ProfileSwitchResponse> SwitchProfileAsync(
        string? profile = null,
        string? persona = null,
        IReadOnlyList<string>? loadOrder = null,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        var requestBody = new RawProfileRequestDto
        {
            Profile = profile,
            Persona = persona,
            LoadOrder = loadOrder,
        };

        RawProfileResponseDto dto = await SendJsonAsync<RawProfileResponseDto>(
                HttpMethod.Post,
                "v1/mods/profile",
                requestBody,
                ct)
            .ConfigureAwait(false);

        return new ProfileSwitchResponse(
            Status: dto.Status ?? "unknown",
            Profile: dto.Profile ?? string.Empty,
            MaxDelegationTier: dto.MaxDelegationTier,
            Persona: dto.Persona ?? string.Empty,
            Mods: dto.Mods ?? Array.Empty<string>(),
            SwitchElapsedMs: dto.SwitchElapsedMs);
    }

    /// <summary>
    /// Dynamically registers and mounts a pure-data <c>.aimod</c> directory (<c>POST /v1/mods/mount</c>).
    /// Throws <see cref="EngramKernelApiException"/> (HTTP 403, <c>mod_security_violation</c>) if forbidden executables are detected.
    /// </summary>
    public async Task<ModMountResponse> MountModAsync(
        string modPath,
        bool activate = true,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(modPath))
        {
            throw new ArgumentException("Mod directory path must not be empty.", nameof(modPath));
        }

        var requestBody = new RawMountRequestDto
        {
            Path = modPath,
            Activate = activate,
        };

        RawMountResponseDto dto = await SendJsonAsync<RawMountResponseDto>(
                HttpMethod.Post,
                "v1/mods/mount",
                requestBody,
                ct)
            .ConfigureAwait(false);

        return new ModMountResponse(
            Status: dto.Status ?? "unknown",
            ModId: dto.ModId ?? string.Empty,
            DisplayName: dto.DisplayName ?? string.Empty,
            Activated: dto.Activated,
            Mods: dto.Mods ?? Array.Empty<string>(),
            SwitchElapsedMs: dto.SwitchElapsedMs);
    }

    /// <summary>
    /// Dynamically unmounts a mounted <c>.aimod</c> package by ID, or all active mods when <paramref name="modId"/> is <c>"*"</c>.
    /// </summary>
    public async Task<ModUnmountResponse> UnmountModAsync(
        string modId = "*",
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(modId))
        {
            throw new ArgumentException("Mod ID must not be empty (use \"*\" to unmount all).", nameof(modId));
        }

        var requestBody = new RawUnmountRequestDto { ModId = modId };

        RawUnmountResponseDto dto = await SendJsonAsync<RawUnmountResponseDto>(
                HttpMethod.Post,
                "v1/mods/unmount",
                requestBody,
                ct)
            .ConfigureAwait(false);

        return new ModUnmountResponse(
            Status: dto.Status ?? "unknown",
            UnmountedModId: dto.UnmountedModId ?? modId,
            Mods: dto.Mods ?? Array.Empty<string>(),
            SwitchElapsedMs: dto.SwitchElapsedMs);
    }

    private async Task<TResponse> SendJsonAsync<TResponse>(
        HttpMethod method,
        string relativePath,
        object? payload,
        CancellationToken ct)
    {
        var requestUri = new Uri(_baseUri, relativePath);
        using var request = new HttpRequestMessage(method, requestUri);
        request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));

        if (payload is not null)
        {
            string json = JsonSerializer.Serialize(payload, payload.GetType(), SerializerOptions);
            request.Content = new StringContent(json, Encoding.UTF8, "application/json");
        }

        using HttpResponseMessage response = await _http
            .SendAsync(request, HttpCompletionOption.ResponseContentRead, ct)
            .ConfigureAwait(false);

        string bodyText = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);

        if (!response.IsSuccessStatusCode)
        {
            throw CreateApiException(response.StatusCode, bodyText);
        }

        TResponse? parsed;
        try
        {
            parsed = JsonSerializer.Deserialize<TResponse>(bodyText, SerializerOptions);
        }
        catch (JsonException ex)
        {
            throw new EngramKernelApiException(
                (int)response.StatusCode,
                "invalid_json_response",
                $"Failed to deserialize response from {relativePath}: {ex.Message}",
                bodyText,
                ex);
        }

        if (parsed is null)
        {
            throw new EngramKernelApiException(
                (int)response.StatusCode,
                "empty_json_response",
                $"Daemon returned null JSON payload for {relativePath}.",
                bodyText);
        }

        return parsed;
    }

    private static EngramKernelApiException CreateApiException(HttpStatusCode statusCode, string bodyText)
    {
        string errCode = "http_error";
        string errMsg = string.IsNullOrWhiteSpace(bodyText)
            ? $"HTTP {(int)statusCode} ({statusCode})"
            : bodyText;

        try
        {
            RawErrorDto? err = JsonSerializer.Deserialize<RawErrorDto>(bodyText, SerializerOptions);
            if (err is not null)
            {
                if (!string.IsNullOrWhiteSpace(err.Error))
                {
                    errCode = err.Error;
                }
                if (!string.IsNullOrWhiteSpace(err.Message))
                {
                    errMsg = err.Message;
                }
            }
        }
        catch (JsonException)
        {
            // Keep raw response text as fallback message
        }

        return new EngramKernelApiException((int)statusCode, errCode, errMsg, bodyText);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        if (_ownsHttpClient)
        {
            _http.Dispose();
        }
    }

    // =========================================================================
    // Internal Wire DTOs matching poc/poc_a_router/ek_daemon.py JSON schema
    // =========================================================================

    private sealed class RawErrorDto
    {
        [JsonPropertyName("error")]
        public string? Error { get; set; }

        [JsonPropertyName("message")]
        public string? Message { get; set; }
    }

    private sealed class RawStatusDto
    {
        [JsonPropertyName("status")]
        public string? Status { get; set; }

        [JsonPropertyName("model_id")]
        public string? ModelId { get; set; }

        [JsonPropertyName("engine_mode")]
        public string? EngineMode { get; set; }

        [JsonPropertyName("engine_name")]
        public string? EngineName { get; set; }

        [JsonPropertyName("device")]
        public string? Device { get; set; }

        [JsonPropertyName("uptime_s")]
        public double UptimeS { get; set; }

        [JsonPropertyName("profile")]
        public string? Profile { get; set; }

        [JsonPropertyName("max_delegation_tier")]
        public int MaxDelegationTier { get; set; }

        [JsonPropertyName("persona")]
        public string? Persona { get; set; }

        [JsonPropertyName("available_personas")]
        public string[]? AvailablePersonas { get; set; }

        [JsonPropertyName("mods")]
        public string[]? Mods { get; set; }

        [JsonPropertyName("registered_mods")]
        public string[]? RegisteredMods { get; set; }

        [JsonPropertyName("last_hot_swap_ms")]
        public double LastHotSwapMs { get; set; }

        [JsonPropertyName("stats")]
        public RawStatsDto? Stats { get; set; }

        [JsonPropertyName("memory_mb")]
        public RawMemoryMbDto? MemoryMb { get; set; }
    }

    private sealed class RawStatsDto
    {
        [JsonPropertyName("total_turns")]
        public int TotalTurns { get; set; }

        [JsonPropertyName("l1_engram_hit_turns")]
        public int L1EngramHitTurns { get; set; }

        [JsonPropertyName("l1_engram_hits_total")]
        public int L1EngramHitsTotal { get; set; }

        [JsonPropertyName("l2_chunk_hit_turns")]
        public int L2ChunkHitTurns { get; set; }

        [JsonPropertyName("l2_chunks_used_total")]
        public int L2ChunksUsedTotal { get; set; }

        [JsonPropertyName("verified_l2_cache_hits")]
        public int VerifiedL2CacheHits { get; set; }

        [JsonPropertyName("delegated_turns")]
        public int DelegatedTurns { get; set; }

        [JsonPropertyName("last_turn_wall_ms")]
        public double LastTurnWallMs { get; set; }

        [JsonPropertyName("last_ttft_ms")]
        public double LastTtftMs { get; set; }

        [JsonPropertyName("last_tpot_ms")]
        public double LastTpotMs { get; set; }

        [JsonPropertyName("last_throughput_tok_s")]
        public double LastThroughputTokS { get; set; }
    }

    private sealed class RawMemoryMbDto
    {
        [JsonPropertyName("working_set_mb")]
        public double WorkingSetMb { get; set; }

        [JsonPropertyName("private_mb")]
        public double PrivateMb { get; set; }

        [JsonPropertyName("uss_mb")]
        public double UssMb { get; set; }
    }

    private sealed class RawChatMessageDto
    {
        [JsonPropertyName("role")]
        public string Role { get; set; } = string.Empty;

        [JsonPropertyName("content")]
        public string Content { get; set; } = string.Empty;
    }

    private sealed class RawChatRequestDto
    {
        [JsonPropertyName("messages")]
        public List<RawChatMessageDto> Messages { get; set; } = new();

        [JsonPropertyName("persona")]
        public string? Persona { get; set; }

        [JsonPropertyName("profile")]
        public string? Profile { get; set; }
    }

    private sealed class RawChatChoiceDto
    {
        [JsonPropertyName("index")]
        public int Index { get; set; }

        [JsonPropertyName("message")]
        public RawChatMessageDto? Message { get; set; }

        [JsonPropertyName("finish_reason")]
        public string? FinishReason { get; set; }
    }

    private sealed class RawEkMetaDto
    {
        [JsonPropertyName("action")]
        public string? Action { get; set; }

        [JsonPropertyName("fsm_steps")]
        public int FsmSteps { get; set; }

        [JsonPropertyName("l1_engram_hits")]
        public int L1EngramHits { get; set; }

        [JsonPropertyName("l2_chunks_used")]
        public string[]? L2ChunksUsed { get; set; }

        [JsonPropertyName("used_verified_l2_cache")]
        public bool UsedVerifiedL2Cache { get; set; }

        [JsonPropertyName("delegated_worker_id")]
        public string? DelegatedWorkerId { get; set; }

        [JsonPropertyName("direct_artifact")]
        public string? DirectArtifact { get; set; }

        [JsonPropertyName("turn_wall_ms")]
        public double TurnWallMs { get; set; }

        [JsonPropertyName("ttft_ms")]
        public double TtftMs { get; set; }

        [JsonPropertyName("tpot_ms")]
        public double TpotMs { get; set; }

        [JsonPropertyName("throughput_tok_s")]
        public double ThroughputTokS { get; set; }

        [JsonPropertyName("tokens_generated")]
        public int TokensGenerated { get; set; }

        [JsonPropertyName("profile")]
        public string? Profile { get; set; }

        [JsonPropertyName("persona")]
        public string? Persona { get; set; }

        [JsonPropertyName("l2_auto_prefetched")]
        public bool L2AutoPrefetched { get; set; }
    }

    private sealed class RawChatResponseDto
    {
        [JsonPropertyName("id")]
        public string? Id { get; set; }

        [JsonPropertyName("model")]
        public string? Model { get; set; }

        [JsonPropertyName("choices")]
        public List<RawChatChoiceDto>? Choices { get; set; }

        [JsonPropertyName("ek_meta")]
        public RawEkMetaDto? EkMeta { get; set; }
    }

    private sealed class RawProfileRequestDto
    {
        [JsonPropertyName("profile")]
        public string? Profile { get; set; }

        [JsonPropertyName("persona")]
        public string? Persona { get; set; }

        [JsonPropertyName("load_order")]
        public IReadOnlyList<string>? LoadOrder { get; set; }
    }

    private sealed class RawProfileResponseDto
    {
        [JsonPropertyName("status")]
        public string? Status { get; set; }

        [JsonPropertyName("profile")]
        public string? Profile { get; set; }

        [JsonPropertyName("max_delegation_tier")]
        public int MaxDelegationTier { get; set; }

        [JsonPropertyName("persona")]
        public string? Persona { get; set; }

        [JsonPropertyName("mods")]
        public string[]? Mods { get; set; }

        [JsonPropertyName("switch_elapsed_ms")]
        public double SwitchElapsedMs { get; set; }
    }

    private sealed class RawMountRequestDto
    {
        [JsonPropertyName("path")]
        public string Path { get; set; } = string.Empty;

        [JsonPropertyName("activate")]
        public bool Activate { get; set; } = true;
    }

    private sealed class RawMountResponseDto
    {
        [JsonPropertyName("status")]
        public string? Status { get; set; }

        [JsonPropertyName("mod_id")]
        public string? ModId { get; set; }

        [JsonPropertyName("display_name")]
        public string? DisplayName { get; set; }

        [JsonPropertyName("activated")]
        public bool Activated { get; set; }

        [JsonPropertyName("mods")]
        public string[]? Mods { get; set; }

        [JsonPropertyName("switch_elapsed_ms")]
        public double SwitchElapsedMs { get; set; }
    }

    private sealed class RawUnmountRequestDto
    {
        [JsonPropertyName("mod_id")]
        public string ModId { get; set; } = "*";
    }

    private sealed class RawUnmountResponseDto
    {
        [JsonPropertyName("status")]
        public string? Status { get; set; }

        [JsonPropertyName("unmounted_mod_id")]
        public string? UnmountedModId { get; set; }

        [JsonPropertyName("mods")]
        public string[]? Mods { get; set; }

        [JsonPropertyName("switch_elapsed_ms")]
        public double SwitchElapsedMs { get; set; }
    }
}
