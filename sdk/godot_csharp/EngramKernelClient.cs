// engram-kernel-ai .NET 8 / C# 12 Single-File Async Client SDK v1.0
// Zero external NuGet dependencies — relies strictly on System.Net.Http & System.Text.Json.
// Drop this file directly into any Godot 4 (.NET), Unity/Desktop, or .NET 8+ project.
// Backward-compatible with v0.1..v0.14 Godot C# contracts while adding v0.15 SDK v1 capabilities:
// - :18080 (daemon) & :18088 (game launcher) endpoints + --startup-nonce handshake
// - X-Engram-Priority (P0/P1/P2) & X-Engram-NPC-ID request headers
// - roleplay_world metadata ([mood], dialogue_source, dialogue_bank_mode)
// - 50 Hz lip-sync & HUD SSE stream subscription (GET /v1/hud/events)
// - Track C Async Dual-Brain job tickets (/v1/jobs/*) & Turn-Taking Gate control
// - Pure-data Mod introspection (GET /v1/mods/introspect)

#nullable enable

using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace EngramKernel.Client;

/// <summary>NPU preemptive scheduler priority levels (<c>X-Engram-Priority</c>).</summary>
public enum EngramPriority
{
    P0 = 0,
    P1 = 1,
    P2 = 2,
}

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

/// <summary>Exception thrown when <c>--startup-nonce</c> daemon ownership verification fails.</summary>
public sealed class StartupNonceMismatchException : Exception
{
    public StartupNonceMismatchException(string message) : base(message) { }
}

/// <summary>Structured response returned by <c>GET /health</c> for startup-nonce handshake.</summary>
public sealed record KernelHealthResponse(
    string Status,
    string StartupPhase,
    bool Ready,
    string ServiceId,
    string? StartupNonce,
    string ModelId,
    string Device);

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

/// <summary>Rich options for SDK v1 <c>POST /v1/chat/completions</c> calls.</summary>
public sealed record KernelChatOptions(
    string UserPrompt,
    string? Persona = null,
    string? Profile = null,
    string? SystemPrompt = null,
    string? Model = null,
    EngramPriority? Priority = null,
    string? NpcId = null,
    string? DialogueBankMode = null,
    bool AsyncJob = false,
    bool AutoAsyncTriage = false,
    string? WorkerLane = null);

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
    bool L2AutoPrefetched,
    string? GatewayRoute = null,
    string? ModKind = null,
    string? RoleplayModId = null,
    string? RpSubroute = null,
    string? DialogueSource = null,
    string? DialogueBankMode = null,
    string? MoodTag = null,
    IReadOnlyList<string>? BeatMoodTags = null,
    string? MatchedTopicId = null,
    string? AsyncJobId = null,
    double? AckLatencyMs = null,
    string? WorkerLane = null,
    double? JobBlockingMs = null)
{
    /// <summary>Backward-compatible 19-element Deconstruct matching v0.1..v0.14 Godot SDK callers.</summary>
    public void Deconstruct(
        out string id,
        out string model,
        out string content,
        out string finishReason,
        out string action,
        out int fsmSteps,
        out int l1EngramHits,
        out IReadOnlyList<string> l2ChunksUsed,
        out bool usedVerifiedL2Cache,
        out string? delegatedWorkerId,
        out string? directArtifact,
        out double turnWallMs,
        out double ttftMs,
        out double tpotMs,
        out double throughputTokS,
        out int tokensGenerated,
        out string profile,
        out string persona,
        out bool l2AutoPrefetched)
    {
        id = Id;
        model = Model;
        content = Content;
        finishReason = FinishReason;
        action = Action;
        fsmSteps = FsmSteps;
        l1EngramHits = L1EngramHits;
        l2ChunksUsed = L2ChunksUsed;
        usedVerifiedL2Cache = UsedVerifiedL2Cache;
        delegatedWorkerId = DelegatedWorkerId;
        directArtifact = DirectArtifact;
        turnWallMs = TurnWallMs;
        ttftMs = TtftMs;
        tpotMs = TpotMs;
        throughputTokS = ThroughputTokS;
        tokensGenerated = TokensGenerated;
        profile = Profile;
        persona = Persona;
        l2AutoPrefetched = L2AutoPrefetched;
    }
}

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

/// <summary>Single viseme peak in 50 Hz lip-sync metadata.</summary>
public sealed record VisemePeak(int TMs, double Level, string Viseme);

/// <summary>50 Hz lip-sync envelope attached to <c>tts_speech</c> / <c>tts_speech_chunk</c> HUD SSE events.</summary>
public sealed record LipSyncAudioMeta(
    double DurationMs,
    int SampleRate,
    double PeakDbfs,
    double ActiveRatio,
    IReadOnlyList<double> RmsEnvelope50Hz,
    IReadOnlyList<VisemePeak> VisemePeaks);

/// <summary>Standardized HUD / 3D-avatar / Track C job SSE event from <c>GET /v1/hud/events</c>.</summary>
public sealed record HudOverlayEvent(
    string EventId,
    int Seq,
    double Timestamp,
    string EventType,
    string CommittedText,
    string ProvisionalText,
    string TtsCommitDelta,
    string EmotionHint,
    string PersonaId,
    string? UtteranceId,
    int? ChunkIndex,
    bool? IsFinalChunk,
    LipSyncAudioMeta? AudioMeta,
    string? JobId,
    JsonElement? JobMeta);

/// <summary>Track C Turn-Taking Gate snapshot.</summary>
public sealed record TurnTakingGateState(
    bool VadSpeaking,
    bool TtsPlaying,
    string PresenceMode,
    double MinSilenceGapSec,
    bool CanSpeakNow,
    int CollisionCount,
    int SpokenDeliveries,
    int HudOnlyDeliveries,
    int HeldEvaluations);

/// <summary>Track C asynchronous dual-brain job ticket (<c>/v1/jobs/*</c>).</summary>
public sealed record AsyncJobTicket(
    string JobId,
    string Title,
    string QueryScrubbed,
    string State,
    string AckText,
    double AckLatencyMs,
    string WorkerLane,
    string? WorkerId,
    string PersonaId,
    string NpcId,
    string CurrentStep,
    double ProgressPct,
    string ResultSummary,
    string ResultDetail,
    string? ErrorMessage,
    string NotificationState,
    string? HoldReason,
    bool SpokenDelivered,
    bool HudCardDelivered,
    int DelegationHops);

/// <summary>Track C job completion notification emitted through the Turn-Taking Gate.</summary>
public sealed record JobNotificationItem(
    string JobId,
    string Title,
    string State,
    string WorkerLane,
    string DeliveryMode,
    bool SpokenAllowed,
    bool SpokenSuppressed,
    string? HoldReason,
    string SpokenText,
    string Summary,
    string Detail,
    double DeliveredTs);

/// <summary>Result of <c>GET /v1/jobs/ready_notifications</c>.</summary>
public sealed record JobNotificationsResponse(
    int DeliveredCount,
    int HeldCount,
    IReadOnlyList<JobNotificationItem> Notifications,
    TurnTakingGateState TurnTakingGate);

/// <summary>Result of <c>GET /v1/jobs</c>.</summary>
public sealed record AsyncJobListResponse(
    int Total,
    int ActiveCount,
    int PendingNotifications,
    IReadOnlyList<AsyncJobTicket> Jobs,
    TurnTakingGateState TurnTakingGate);

/// <summary>Pure-data cartridge metadata entry from <c>GET /v1/mods/introspect</c>.</summary>
public sealed record ModIntrospectionItem(
    string ModId,
    string DisplayName,
    string ModKind,
    string Version,
    string OverrideMode,
    bool Active,
    bool Pinned,
    string Source,
    string? DialogueBankMode,
    bool PureDataVerified);

/// <summary>Result of <c>GET /v1/mods/introspect</c>.</summary>
public sealed record ModIntrospectionResponse(
    string Profile,
    string Persona,
    int Total,
    IReadOnlyList<ModIntrospectionItem> Mods);

/// <summary>
/// Non-blocking async HTTP &amp; SSE client for the resident <c>engram-kernel-ai</c> NPU/GPU micro-daemon
/// (<c>ek_cli.py serve</c>). Safe to invoke from Godot 4 C# nodes and .NET 8 apps without blocking
/// the UI/render thread: all internal awaits use <c>ConfigureAwait(false)</c>.
/// </summary>
public sealed class EngramKernelClient : IDisposable
{
    public const string DefaultBaseUrl = "http://127.0.0.1:18080";
    public const string DefaultGameLauncherBaseUrl = "http://127.0.0.1:18088";
    public const string ExpectedServiceId = "engram-kernel-ai";

    private static readonly Regex MoodTagRegex = new(
        @"^\s*\[([a-zA-Z][a-zA-Z0-9_-]{0,23})\]",
        RegexOptions.Compiled);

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

    /// <summary>Extracts a leading <c>[mood]</c> tag (e.g. <c>[happy]</c>) from assistant reply text.</summary>
    public static string? ExtractMoodTag(string? content)
    {
        if (string.IsNullOrEmpty(content))
        {
            return null;
        }
        Match m = MoodTagRegex.Match(content);
        return m.Success ? m.Groups[1].Value.ToLowerInvariant() : null;
    }

    private static string PriorityToWireValue(EngramPriority priority) => priority switch
    {
        EngramPriority.P0 => "p0",
        EngramPriority.P1 => "p1",
        EngramPriority.P2 => "p2",
        _ => "p1",
    };

    /// <summary>Queries <c>GET /health</c> for lifecycle readiness, <c>service_id</c>, and <c>startup_nonce</c>.</summary>
    public async Task<KernelHealthResponse> GetHealthAsync(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        RawHealthDto dto = await SendJsonAsync<RawHealthDto>(HttpMethod.Get, "health", payload: null, extraHeaders: null, ct)
            .ConfigureAwait(false);

        string phase = dto.StartupPhase ?? dto.Status ?? "unknown";
        bool ready = dto.Ready ?? (phase == "ready" || dto.Status == "ok");
        return new KernelHealthResponse(
            Status: dto.Status ?? "unknown",
            StartupPhase: phase,
            Ready: ready,
            ServiceId: dto.ServiceId ?? string.Empty,
            StartupNonce: dto.StartupNonce,
            ModelId: dto.ModelId ?? string.Empty,
            Device: dto.Device ?? string.Empty);
    }

    /// <summary>Verifies <c>service_id == "engram-kernel-ai"</c> and exact <c>--startup-nonce</c> match.</summary>
    public async Task<KernelHealthResponse> VerifyStartupNonceAsync(string expectedNonce, CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(expectedNonce))
        {
            throw new ArgumentException("Expected startup nonce must not be empty.", nameof(expectedNonce));
        }

        KernelHealthResponse health = await GetHealthAsync(ct).ConfigureAwait(false);
        if (!string.Equals(health.ServiceId, ExpectedServiceId, StringComparison.Ordinal))
        {
            throw new StartupNonceMismatchException(
                $"Unexpected service_id '{health.ServiceId}'; expected '{ExpectedServiceId}'.");
        }
        if (!string.Equals(health.StartupNonce, expectedNonce, StringComparison.Ordinal))
        {
            throw new StartupNonceMismatchException(
                $"startup_nonce mismatch: expected '{expectedNonce}', got '{health.StartupNonce ?? string.Empty}'.");
        }
        return health;
    }

    /// <summary>Queries <c>GET /v1/status</c> for device, active profile/mods, counters, and RAM telemetry.</summary>
    public async Task<KernelStatusResponse> GetStatusAsync(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        RawStatusDto dto = await SendJsonAsync<RawStatusDto>(HttpMethod.Get, "v1/status", payload: null, extraHeaders: null, ct)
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
    /// Backward-compatible chat helper calling <c>POST /v1/chat/completions</c>.
    /// </summary>
    public Task<KernelChatResponse> ChatAsync(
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
        return ChatAsync(
            new KernelChatOptions(
                UserPrompt: userPrompt,
                Persona: persona,
                Profile: profile,
                SystemPrompt: systemPrompt),
            ct);
    }

    /// <summary>
    /// Full SDK v1 chat turn supporting <c>X-Engram-Priority</c>, <c>X-Engram-NPC-ID</c>,
    /// <c>roleplay_world</c> metadata (<c>[mood]</c>, <c>dialogue_source</c>, <c>dialogue_bank_mode</c>),
    /// and Track C async dual-brain dispatch.
    /// </summary>
    public async Task<KernelChatResponse> ChatAsync(
        KernelChatOptions options,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrWhiteSpace(options.UserPrompt))
        {
            throw new ArgumentException("User prompt must not be empty.", nameof(options));
        }

        var messages = new List<RawChatMessageDto>(2);
        if (!string.IsNullOrWhiteSpace(options.SystemPrompt))
        {
            messages.Add(new RawChatMessageDto { Role = "system", Content = options.SystemPrompt });
        }
        messages.Add(new RawChatMessageDto { Role = "user", Content = options.UserPrompt });

        string? prioWire = options.Priority.HasValue ? PriorityToWireValue(options.Priority.Value) : null;
        string? npcClean = string.IsNullOrWhiteSpace(options.NpcId) ? null : options.NpcId.Trim();

        var requestBody = new RawChatRequestDto
        {
            Messages = messages,
            Persona = string.IsNullOrWhiteSpace(options.Persona) ? null : options.Persona,
            Profile = string.IsNullOrWhiteSpace(options.Profile) ? null : options.Profile,
            Model = string.IsNullOrWhiteSpace(options.Model) ? null : options.Model,
            Priority = prioWire,
            NpcId = npcClean,
            DialogueBankMode = string.IsNullOrWhiteSpace(options.DialogueBankMode) ? null : options.DialogueBankMode,
            AsyncJob = options.AsyncJob ? true : null,
            AutoAsyncTriage = options.AutoAsyncTriage ? true : null,
            WorkerLane = string.IsNullOrWhiteSpace(options.WorkerLane) ? null : options.WorkerLane,
        };

        Dictionary<string, string>? headers = null;
        if (prioWire is not null || npcClean is not null)
        {
            headers = new Dictionary<string, string>(2);
            if (prioWire is not null)
            {
                headers["X-Engram-Priority"] = prioWire;
            }
            if (npcClean is not null)
            {
                headers["X-Engram-NPC-ID"] = npcClean;
            }
        }

        RawChatResponseDto dto = await SendJsonAsync<RawChatResponseDto>(
                HttpMethod.Post,
                "v1/chat/completions",
                requestBody,
                headers,
                ct)
            .ConfigureAwait(false);

        RawChatChoiceDto? firstChoice = dto.Choices is { Count: > 0 } ? dto.Choices[0] : null;
        RawEkMetaDto? meta = dto.EkMeta;
        string content = firstChoice?.Message?.Content ?? string.Empty;
        string? moodTag = !string.IsNullOrWhiteSpace(meta?.SanitizeMeta?.MoodTag)
            ? meta!.SanitizeMeta!.MoodTag!.ToLowerInvariant()
            : ExtractMoodTag(content);

        return new KernelChatResponse(
            Id: dto.Id ?? string.Empty,
            Model: dto.Model ?? string.Empty,
            Content: content,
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
            L2AutoPrefetched: meta?.L2AutoPrefetched ?? false,
            GatewayRoute: meta?.GatewayRoute,
            ModKind: meta?.ModKind,
            RoleplayModId: meta?.RoleplayModId,
            RpSubroute: meta?.RpSubroute,
            DialogueSource: meta?.DialogueSource,
            DialogueBankMode: meta?.DialogueBankMode,
            MoodTag: moodTag,
            BeatMoodTags: meta?.SanitizeMeta?.BeatMoodTags ?? Array.Empty<string>(),
            MatchedTopicId: meta?.MatchedTopicId,
            AsyncJobId: meta?.AsyncJobId,
            AckLatencyMs: meta?.AckLatencyMs,
            WorkerLane: meta?.WorkerLane,
            JobBlockingMs: meta?.JobBlockingMs);
    }

    // =========================================================================
    // Track C Async Dual-Brain Jobs (/v1/jobs/*)
    // =========================================================================

    private static string ValidateJobId(string jobId)
    {
        if (string.IsNullOrWhiteSpace(jobId))
        {
            throw new ArgumentException("Job ID must not be empty.", nameof(jobId));
        }
        string trimmed = jobId.Trim();
        if (trimmed.Contains('/') || trimmed.Contains('\\') ||
            string.Equals(trimmed, "turn_taking", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(trimmed, "ready_notifications", StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException($"Invalid job ID: '{jobId}'.", nameof(jobId));
        }
        return trimmed;
    }

    private static AsyncJobTicket RequireValidJobTicket(RawJobEnvelopeDto dto, string context)
    {
        if (dto.Job is null || string.IsNullOrWhiteSpace(dto.Job.JobId))
        {
            throw new EngramKernelApiException(
                500,
                "invalid_job_response",
                $"Daemon response for {context} did not contain a valid job ticket.");
        }
        return ToJobTicket(dto.Job);
    }

    /// <summary>Submits an async dual-brain job ticket (<c>POST /v1/jobs</c>) and returns the fast ack ticket.</summary>
    public async Task<AsyncJobTicket> SubmitJobAsync(
        string query,
        string? title = null,
        string? workerLane = null,
        string? persona = null,
        string? npcId = null,
        CancellationToken ct = default,
        IReadOnlyDictionary<string, object?>? metadata = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(query))
        {
            throw new ArgumentException("Job query must not be empty.", nameof(query));
        }

        string? npcClean = string.IsNullOrWhiteSpace(npcId) ? null : npcId.Trim();
        var body = new RawJobSubmitRequestDto
        {
            Query = query.Trim(),
            Title = title,
            WorkerLane = workerLane,
            Persona = persona,
            NpcId = npcClean,
            Metadata = metadata,
        };
        Dictionary<string, string>? headers = npcClean is not null
            ? new Dictionary<string, string> { ["X-Engram-NPC-ID"] = npcClean }
            : null;

        RawJobEnvelopeDto dto = await SendJsonAsync<RawJobEnvelopeDto>(HttpMethod.Post, "v1/jobs", body, headers, ct)
            .ConfigureAwait(false);
        return RequireValidJobTicket(dto, "POST /v1/jobs");
    }

    /// <summary>Lists Track C background jobs (<c>GET /v1/jobs</c>).</summary>
    public async Task<AsyncJobListResponse> ListJobsAsync(
        string? state = null,
        int limit = 50,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string path = $"v1/jobs?limit={Math.Max(1, limit)}";
        if (!string.IsNullOrWhiteSpace(state))
        {
            path += $"&state={Uri.EscapeDataString(state.Trim())}";
        }
        RawJobListDto dto = await SendJsonAsync<RawJobListDto>(HttpMethod.Get, path, null, null, ct)
            .ConfigureAwait(false);
        var list = new List<AsyncJobTicket>(dto.Jobs?.Count ?? 0);
        if (dto.Jobs is not null)
        {
            foreach (RawJobDto j in dto.Jobs)
            {
                list.Add(ToJobTicket(j));
            }
        }
        return new AsyncJobListResponse(
            Total: dto.Total,
            ActiveCount: dto.ActiveCount,
            PendingNotifications: dto.PendingNotifications,
            Jobs: list,
            TurnTakingGate: ToTurnTaking(dto.TurnTakingGate));
    }

    /// <summary>Queries a single Track C background job ticket (<c>GET /v1/jobs/{jobId}</c>).</summary>
    public async Task<AsyncJobTicket> GetJobAsync(string jobId, CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string safeId = ValidateJobId(jobId);
        string path = $"v1/jobs/{Uri.EscapeDataString(safeId)}";
        RawJobEnvelopeDto dto = await SendJsonAsync<RawJobEnvelopeDto>(HttpMethod.Get, path, null, null, ct)
            .ConfigureAwait(false);
        return RequireValidJobTicket(dto, $"GET /{path}");
    }

    /// <summary>Cancels a queued or running Track C background job (<c>POST /v1/jobs/{jobId}/cancel</c>).</summary>
    public async Task<AsyncJobTicket> CancelJobAsync(string jobId, CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string safeId = ValidateJobId(jobId);
        string path = $"v1/jobs/{Uri.EscapeDataString(safeId)}/cancel";
        RawJobEnvelopeDto dto = await SendJsonAsync<RawJobEnvelopeDto>(HttpMethod.Post, path, new Dictionary<string, object>(), null, ct)
            .ConfigureAwait(false);
        return RequireValidJobTicket(dto, $"POST /{path}");
    }

    /// <summary>Queries current Track C Turn-Taking Gate state (<c>GET /v1/jobs/turn_taking</c>).</summary>
    public async Task<TurnTakingGateState> GetTurnTakingStateAsync(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        RawTurnTakingEnvelopeDto dto = await SendJsonAsync<RawTurnTakingEnvelopeDto>(
                HttpMethod.Get,
                "v1/jobs/turn_taking",
                null,
                null,
                ct)
            .ConfigureAwait(false);
        return ToTurnTaking(dto.TurnTakingGate);
    }

    /// <summary>Polls/flushes Track C Turn-Taking Gate completion notifications (<c>GET /v1/jobs/ready_notifications</c>).</summary>
    public async Task<JobNotificationsResponse> GetReadyNotificationsAsync(
        bool flush = true,
        bool consume = false,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string path = $"v1/jobs/ready_notifications?flush={(flush ? 1 : 0)}&consume={(consume ? 1 : 0)}";
        RawJobNotificationsDto dto = await SendJsonAsync<RawJobNotificationsDto>(HttpMethod.Get, path, null, null, ct)
            .ConfigureAwait(false);

        var items = new List<JobNotificationItem>(dto.Notifications?.Count ?? 0);
        if (dto.Notifications is not null)
        {
            foreach (RawJobNotificationDto n in dto.Notifications)
            {
                items.Add(new JobNotificationItem(
                    JobId: n.JobId ?? string.Empty,
                    Title: n.Title ?? string.Empty,
                    State: n.State ?? string.Empty,
                    WorkerLane: n.WorkerLane ?? string.Empty,
                    DeliveryMode: n.DeliveryMode ?? string.Empty,
                    SpokenAllowed: n.SpokenAllowed,
                    SpokenSuppressed: n.SpokenSuppressed,
                    HoldReason: n.HoldReason,
                    SpokenText: n.SpokenText ?? string.Empty,
                    Summary: n.Summary ?? string.Empty,
                    Detail: n.Detail ?? string.Empty,
                    DeliveredTs: n.DeliveredTs));
            }
        }
        return new JobNotificationsResponse(
            DeliveredCount: dto.DeliveredCount,
            HeldCount: dto.HeldCount,
            Notifications: items,
            TurnTakingGate: ToTurnTaking(dto.TurnTakingGate));
    }

    /// <summary>Updates Turn-Taking Gate signals (<c>POST /v1/jobs/turn_taking</c>).</summary>
    public async Task<TurnTakingGateState> UpdateTurnTakingStateAsync(
        bool? vadSpeaking = null,
        bool? ttsPlaying = null,
        string? presenceMode = null,
        double? minSilenceGapSec = null,
        bool speechEndedNow = false,
        bool flush = true,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var body = new RawTurnTakingUpdateDto
        {
            VadSpeaking = vadSpeaking,
            TtsPlaying = ttsPlaying,
            PresenceMode = presenceMode,
            MinSilenceGapSec = minSilenceGapSec,
            SpeechEndedNow = speechEndedNow,
            Flush = flush,
        };
        RawTurnTakingEnvelopeDto dto = await SendJsonAsync<RawTurnTakingEnvelopeDto>(
                HttpMethod.Post,
                "v1/jobs/turn_taking",
                body,
                null,
                ct)
            .ConfigureAwait(false);
        return ToTurnTaking(dto.TurnTakingGate);
    }

    /// <summary>Polls until a Track C async job reaches a terminal state (<c>completed</c>/<c>failed</c>/<c>cancelled</c>).</summary>
    public async Task<AsyncJobTicket> WaitForJobAsync(
        string jobId,
        TimeSpan? pollInterval = null,
        TimeSpan? timeout = null,
        CancellationToken ct = default)
    {
        TimeSpan interval = pollInterval ?? TimeSpan.FromMilliseconds(50);
        DateTime deadline = DateTime.UtcNow + (timeout ?? TimeSpan.FromSeconds(30));
        while (true)
        {
            AsyncJobTicket ticket = await GetJobAsync(jobId, ct).ConfigureAwait(false);
            if (ticket.State is "completed" or "failed" or "cancelled")
            {
                return ticket;
            }
            if (DateTime.UtcNow >= deadline)
            {
                throw new TimeoutException($"Timed out waiting for async job '{jobId}' (last state='{ticket.State}').");
            }
            await Task.Delay(interval, ct).ConfigureAwait(false);
        }
    }

    // =========================================================================
    // 50 Hz Lip-Sync & HUD SSE Subscription (GET /v1/hud/events)
    // =========================================================================

    /// <summary>
    /// Streams standardized HUD, 50 Hz lip-sync (<c>tts_speech_chunk</c>), and Track C job events
    /// from <c>GET /v1/hud/events</c> using zero-dependency SSE parsing.
    /// </summary>
    public async IAsyncEnumerable<HudOverlayEvent> StreamHudEventsAsync(
        int replay = 0,
        int maxEvents = 0,
        double timeoutSec = 0.0,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string rel = FormattableString.Invariant(
            $"v1/hud/events?replay={Math.Max(0, replay)}&max_events={Math.Max(0, maxEvents)}&timeout_sec={Math.Max(0.0, timeoutSec):0.###}");
        var requestUri = new Uri(_baseUri, rel);
        using var request = new HttpRequestMessage(HttpMethod.Get, requestUri);
        request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("text/event-stream"));

        using HttpResponseMessage response = await _http
            .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct)
            .ConfigureAwait(false);

        if (!response.IsSuccessStatusCode)
        {
            string errBody = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            throw CreateApiException(response.StatusCode, errBody);
        }

        using Stream stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        using var reader = new StreamReader(stream, Encoding.UTF8);
        var dataLines = new List<string>();

        while (!ct.IsCancellationRequested)
        {
            string? line = await reader.ReadLineAsync(ct).ConfigureAwait(false);
            if (line is null)
            {
                break;
            }
            if (line.Length == 0)
            {
                if (dataLines.Count > 0)
                {
                    string jsonText = string.Join("\n", dataLines);
                    dataLines.Clear();
                    HudOverlayEvent? ev = TryParseHudEvent(jsonText);
                    if (ev is not null)
                    {
                        yield return ev;
                    }
                }
                continue;
            }
            if (line[0] == ':')
            {
                continue;
            }
            if (line.StartsWith("data:", StringComparison.Ordinal))
            {
                dataLines.Add(line.Substring(5).TrimStart());
            }
        }
    }

    // =========================================================================
    // Profile & Mod Management / Introspection
    // =========================================================================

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
                null,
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
                null,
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
                null,
                ct)
            .ConfigureAwait(false);

        return new ModUnmountResponse(
            Status: dto.Status ?? "unknown",
            UnmountedModId: dto.UnmountedModId ?? modId,
            Mods: dto.Mods ?? Array.Empty<string>(),
            SwitchElapsedMs: dto.SwitchElapsedMs);
    }

    /// <summary>Introspects mounted, registered, and shelf <c>.aimod</c> packages (<c>GET /v1/mods/introspect</c>).</summary>
    public async Task<ModIntrospectionResponse> IntrospectModsAsync(
        string? modId = null,
        bool includeShelf = true,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string path = $"v1/mods/introspect?include_shelf={(includeShelf ? 1 : 0)}";
        if (!string.IsNullOrWhiteSpace(modId))
        {
            path += $"&mod_id={Uri.EscapeDataString(modId.Trim())}";
        }
        RawModIntrospectionDto dto = await SendJsonAsync<RawModIntrospectionDto>(HttpMethod.Get, path, null, null, ct)
            .ConfigureAwait(false);

        var items = new List<ModIntrospectionItem>(dto.Mods?.Count ?? 0);
        if (dto.Mods is not null)
        {
            foreach (RawModIntrospectionItemDto m in dto.Mods)
            {
                items.Add(new ModIntrospectionItem(
                    ModId: m.ModId ?? string.Empty,
                    DisplayName: m.DisplayName ?? string.Empty,
                    ModKind: m.ModKind ?? "knowledge",
                    Version: m.Version ?? "0.1.0",
                    OverrideMode: m.OverrideMode ?? "blend",
                    Active: m.Active,
                    Pinned: m.Pinned,
                    Source: m.Source ?? string.Empty,
                    DialogueBankMode: m.DialogueBankMode,
                    PureDataVerified: m.PureDataVerified));
            }
        }
        return new ModIntrospectionResponse(
            Profile: dto.Profile ?? string.Empty,
            Persona: dto.Persona ?? string.Empty,
            Total: dto.Total,
            Mods: items);
    }

    // =========================================================================
    // Transport & Parsing Helpers
    // =========================================================================

    private async Task<TResponse> SendJsonAsync<TResponse>(
        HttpMethod method,
        string relativePath,
        object? payload,
        IReadOnlyDictionary<string, string>? extraHeaders,
        CancellationToken ct)
    {
        var requestUri = new Uri(_baseUri, relativePath);
        using var request = new HttpRequestMessage(method, requestUri);
        request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));

        if (extraHeaders is not null)
        {
            foreach (KeyValuePair<string, string> kv in extraHeaders)
            {
                if (!string.IsNullOrWhiteSpace(kv.Value))
                {
                    request.Headers.TryAddWithoutValidation(kv.Key, kv.Value);
                }
            }
        }

        if (payload is not null)
        {
            string json = JsonSerializer.Serialize(payload, payload.GetType(), SerializerOptions);
            request.Content = new StringContent(json, Encoding.UTF8, "application/json");
        }
        else if (method == HttpMethod.Post)
        {
            request.Content = new StringContent("{}", Encoding.UTF8, "application/json");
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

    private static HudOverlayEvent? TryParseHudEvent(string jsonText)
    {
        try
        {
            RawHudEventDto? dto = JsonSerializer.Deserialize<RawHudEventDto>(jsonText, SerializerOptions);
            if (dto is null)
            {
                return null;
            }
            LipSyncAudioMeta? audioMeta = null;
            if (dto.AudioMeta is not null)
            {
                var peaks = new List<VisemePeak>(dto.AudioMeta.VisemePeaks?.Count ?? 0);
                if (dto.AudioMeta.VisemePeaks is not null)
                {
                    foreach (RawVisemePeakDto p in dto.AudioMeta.VisemePeaks)
                    {
                        peaks.Add(new VisemePeak(p.TMs, p.Level, p.Viseme ?? "sil"));
                    }
                }
                audioMeta = new LipSyncAudioMeta(
                    DurationMs: dto.AudioMeta.DurationMs,
                    SampleRate: dto.AudioMeta.SampleRate,
                    PeakDbfs: dto.AudioMeta.PeakDbfs,
                    ActiveRatio: dto.AudioMeta.ActiveRatio,
                    RmsEnvelope50Hz: dto.AudioMeta.RmsEnvelope50Hz ?? Array.Empty<double>(),
                    VisemePeaks: peaks);
            }
            return new HudOverlayEvent(
                EventId: dto.EventId ?? string.Empty,
                Seq: dto.Seq,
                Timestamp: dto.Timestamp,
                EventType: dto.EventType ?? "overlay",
                CommittedText: dto.CommittedText ?? string.Empty,
                ProvisionalText: dto.ProvisionalText ?? string.Empty,
                TtsCommitDelta: dto.TtsCommitDelta ?? string.Empty,
                EmotionHint: dto.EmotionHint ?? "neutral",
                PersonaId: dto.PersonaId ?? string.Empty,
                UtteranceId: dto.UtteranceId,
                ChunkIndex: dto.ChunkIndex,
                IsFinalChunk: dto.IsFinalChunk,
                AudioMeta: audioMeta,
                JobId: dto.JobId,
                JobMeta: dto.JobMeta);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static TurnTakingGateState ToTurnTaking(RawTurnTakingDto? dto) => new(
        VadSpeaking: dto?.VadSpeaking ?? false,
        TtsPlaying: dto?.TtsPlaying ?? false,
        PresenceMode: dto?.PresenceMode ?? "active",
        MinSilenceGapSec: dto?.MinSilenceGapSec ?? 0.0,
        CanSpeakNow: dto?.CanSpeakNow ?? true,
        CollisionCount: dto?.CollisionCount ?? 0,
        SpokenDeliveries: dto?.SpokenDeliveries ?? 0,
        HudOnlyDeliveries: dto?.HudOnlyDeliveries ?? 0,
        HeldEvaluations: dto?.HeldEvaluations ?? 0);

    private static AsyncJobTicket ToJobTicket(RawJobDto j) => new(
        JobId: j.JobId ?? string.Empty,
        Title: j.Title ?? string.Empty,
        QueryScrubbed: j.QueryScrubbed ?? string.Empty,
        State: j.State ?? "queued",
        AckText: j.AckText ?? string.Empty,
        AckLatencyMs: j.AckLatencyMs,
        WorkerLane: j.WorkerLane ?? string.Empty,
        WorkerId: j.WorkerId,
        PersonaId: j.PersonaId ?? string.Empty,
        NpcId: j.NpcId ?? "default",
        CurrentStep: j.CurrentStep ?? string.Empty,
        ProgressPct: j.ProgressPct,
        ResultSummary: j.ResultSummary ?? string.Empty,
        ResultDetail: j.ResultDetail ?? string.Empty,
        ErrorMessage: j.ErrorMessage,
        NotificationState: j.NotificationState ?? "pending",
        HoldReason: j.HoldReason,
        SpokenDelivered: j.SpokenDelivered,
        HudCardDelivered: j.HudCardDelivered,
        DelegationHops: j.DelegationHops == 0 ? 1 : j.DelegationHops);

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

    private sealed class RawHealthDto
    {
        [JsonPropertyName("status")]
        public string? Status { get; set; }

        [JsonPropertyName("startup_phase")]
        public string? StartupPhase { get; set; }

        [JsonPropertyName("ready")]
        public bool? Ready { get; set; }

        [JsonPropertyName("service_id")]
        public string? ServiceId { get; set; }

        [JsonPropertyName("startup_nonce")]
        public string? StartupNonce { get; set; }

        [JsonPropertyName("model_id")]
        public string? ModelId { get; set; }

        [JsonPropertyName("device")]
        public string? Device { get; set; }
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

        [JsonPropertyName("model")]
        public string? Model { get; set; }

        [JsonPropertyName("priority")]
        public string? Priority { get; set; }

        [JsonPropertyName("npc_id")]
        public string? NpcId { get; set; }

        [JsonPropertyName("dialogue_bank_mode")]
        public string? DialogueBankMode { get; set; }

        [JsonPropertyName("async_job")]
        public bool? AsyncJob { get; set; }

        [JsonPropertyName("auto_async_triage")]
        public bool? AutoAsyncTriage { get; set; }

        [JsonPropertyName("worker_lane")]
        public string? WorkerLane { get; set; }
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

    private sealed class RawSanitizeMetaDto
    {
        [JsonPropertyName("mood_tag")]
        public string? MoodTag { get; set; }

        [JsonPropertyName("beat_mood_tags")]
        public string[]? BeatMoodTags { get; set; }
    }

    private sealed class RawEkMetaDto
    {
        [JsonPropertyName("action")]
        public string? Action { get; set; }

        [JsonPropertyName("gateway_route")]
        public string? GatewayRoute { get; set; }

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

        [JsonPropertyName("mod_kind")]
        public string? ModKind { get; set; }

        [JsonPropertyName("roleplay_mod_id")]
        public string? RoleplayModId { get; set; }

        [JsonPropertyName("rp_subroute")]
        public string? RpSubroute { get; set; }

        [JsonPropertyName("dialogue_source")]
        public string? DialogueSource { get; set; }

        [JsonPropertyName("dialogue_bank_mode")]
        public string? DialogueBankMode { get; set; }

        [JsonPropertyName("matched_topic_id")]
        public string? MatchedTopicId { get; set; }

        [JsonPropertyName("sanitize_meta")]
        public RawSanitizeMetaDto? SanitizeMeta { get; set; }

        [JsonPropertyName("async_job_id")]
        public string? AsyncJobId { get; set; }

        [JsonPropertyName("ack_latency_ms")]
        public double? AckLatencyMs { get; set; }

        [JsonPropertyName("worker_lane")]
        public string? WorkerLane { get; set; }

        [JsonPropertyName("job_blocking_ms")]
        public double? JobBlockingMs { get; set; }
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

    private sealed class RawJobSubmitRequestDto
    {
        [JsonPropertyName("query")]
        public string Query { get; set; } = string.Empty;

        [JsonPropertyName("title")]
        public string? Title { get; set; }

        [JsonPropertyName("worker_lane")]
        public string? WorkerLane { get; set; }

        [JsonPropertyName("persona")]
        public string? Persona { get; set; }

        [JsonPropertyName("npc_id")]
        public string? NpcId { get; set; }

        [JsonPropertyName("metadata")]
        public IReadOnlyDictionary<string, object?>? Metadata { get; set; }
    }

    private sealed class RawTurnTakingDto
    {
        [JsonPropertyName("vad_speaking")]
        public bool VadSpeaking { get; set; }

        [JsonPropertyName("tts_playing")]
        public bool TtsPlaying { get; set; }

        [JsonPropertyName("presence_mode")]
        public string? PresenceMode { get; set; }

        [JsonPropertyName("min_silence_gap_sec")]
        public double MinSilenceGapSec { get; set; }

        [JsonPropertyName("can_speak_now")]
        public bool CanSpeakNow { get; set; }

        [JsonPropertyName("collision_count")]
        public int CollisionCount { get; set; }

        [JsonPropertyName("spoken_deliveries")]
        public int SpokenDeliveries { get; set; }

        [JsonPropertyName("hud_only_deliveries")]
        public int HudOnlyDeliveries { get; set; }

        [JsonPropertyName("held_evaluations")]
        public int HeldEvaluations { get; set; }
    }

    private sealed class RawTurnTakingUpdateDto
    {
        [JsonPropertyName("vad_speaking")]
        public bool? VadSpeaking { get; set; }

        [JsonPropertyName("tts_playing")]
        public bool? TtsPlaying { get; set; }

        [JsonPropertyName("presence_mode")]
        public string? PresenceMode { get; set; }

        [JsonPropertyName("min_silence_gap_sec")]
        public double? MinSilenceGapSec { get; set; }

        [JsonPropertyName("speech_ended_now")]
        public bool SpeechEndedNow { get; set; }

        [JsonPropertyName("flush")]
        public bool Flush { get; set; } = true;
    }

    private sealed class RawTurnTakingEnvelopeDto
    {
        [JsonPropertyName("turn_taking_gate")]
        public RawTurnTakingDto? TurnTakingGate { get; set; }
    }

    private sealed class RawJobDto
    {
        [JsonPropertyName("job_id")]
        public string? JobId { get; set; }

        [JsonPropertyName("title")]
        public string? Title { get; set; }

        [JsonPropertyName("query_scrubbed")]
        public string? QueryScrubbed { get; set; }

        [JsonPropertyName("state")]
        public string? State { get; set; }

        [JsonPropertyName("ack_text")]
        public string? AckText { get; set; }

        [JsonPropertyName("ack_latency_ms")]
        public double AckLatencyMs { get; set; }

        [JsonPropertyName("worker_lane")]
        public string? WorkerLane { get; set; }

        [JsonPropertyName("worker_id")]
        public string? WorkerId { get; set; }

        [JsonPropertyName("persona_id")]
        public string? PersonaId { get; set; }

        [JsonPropertyName("npc_id")]
        public string? NpcId { get; set; }

        [JsonPropertyName("current_step")]
        public string? CurrentStep { get; set; }

        [JsonPropertyName("progress_pct")]
        public double ProgressPct { get; set; }

        [JsonPropertyName("result_summary")]
        public string? ResultSummary { get; set; }

        [JsonPropertyName("result_detail")]
        public string? ResultDetail { get; set; }

        [JsonPropertyName("error_message")]
        public string? ErrorMessage { get; set; }

        [JsonPropertyName("notification_state")]
        public string? NotificationState { get; set; }

        [JsonPropertyName("hold_reason")]
        public string? HoldReason { get; set; }

        [JsonPropertyName("spoken_delivered")]
        public bool SpokenDelivered { get; set; }

        [JsonPropertyName("hud_card_delivered")]
        public bool HudCardDelivered { get; set; }

        [JsonPropertyName("delegation_hops")]
        public int DelegationHops { get; set; }
    }

    private sealed class RawJobEnvelopeDto
    {
        [JsonPropertyName("job")]
        public RawJobDto? Job { get; set; }
    }

    private sealed class RawJobListDto
    {
        [JsonPropertyName("total")]
        public int Total { get; set; }

        [JsonPropertyName("active_count")]
        public int ActiveCount { get; set; }

        [JsonPropertyName("pending_notifications")]
        public int PendingNotifications { get; set; }

        [JsonPropertyName("jobs")]
        public List<RawJobDto>? Jobs { get; set; }

        [JsonPropertyName("turn_taking_gate")]
        public RawTurnTakingDto? TurnTakingGate { get; set; }
    }

    private sealed class RawJobNotificationDto
    {
        [JsonPropertyName("job_id")]
        public string? JobId { get; set; }

        [JsonPropertyName("title")]
        public string? Title { get; set; }

        [JsonPropertyName("state")]
        public string? State { get; set; }

        [JsonPropertyName("worker_lane")]
        public string? WorkerLane { get; set; }

        [JsonPropertyName("delivery_mode")]
        public string? DeliveryMode { get; set; }

        [JsonPropertyName("spoken_allowed")]
        public bool SpokenAllowed { get; set; }

        [JsonPropertyName("spoken_suppressed")]
        public bool SpokenSuppressed { get; set; }

        [JsonPropertyName("hold_reason")]
        public string? HoldReason { get; set; }

        [JsonPropertyName("spoken_text")]
        public string? SpokenText { get; set; }

        [JsonPropertyName("summary")]
        public string? Summary { get; set; }

        [JsonPropertyName("detail")]
        public string? Detail { get; set; }

        [JsonPropertyName("delivered_ts")]
        public double DeliveredTs { get; set; }
    }

    private sealed class RawJobNotificationsDto
    {
        [JsonPropertyName("delivered_count")]
        public int DeliveredCount { get; set; }

        [JsonPropertyName("held_count")]
        public int HeldCount { get; set; }

        [JsonPropertyName("notifications")]
        public List<RawJobNotificationDto>? Notifications { get; set; }

        [JsonPropertyName("turn_taking_gate")]
        public RawTurnTakingDto? TurnTakingGate { get; set; }
    }

    private sealed class RawVisemePeakDto
    {
        [JsonPropertyName("t_ms")]
        public int TMs { get; set; }

        [JsonPropertyName("level")]
        public double Level { get; set; }

        [JsonPropertyName("viseme")]
        public string? Viseme { get; set; }
    }

    private sealed class RawLipSyncAudioMetaDto
    {
        [JsonPropertyName("duration_ms")]
        public double DurationMs { get; set; }

        [JsonPropertyName("sample_rate")]
        public int SampleRate { get; set; }

        [JsonPropertyName("peak_dbfs")]
        public double PeakDbfs { get; set; }

        [JsonPropertyName("active_ratio")]
        public double ActiveRatio { get; set; }

        [JsonPropertyName("rms_envelope_50hz")]
        public double[]? RmsEnvelope50Hz { get; set; }

        [JsonPropertyName("viseme_peaks")]
        public List<RawVisemePeakDto>? VisemePeaks { get; set; }
    }

    private sealed class RawHudEventDto
    {
        [JsonPropertyName("event_id")]
        public string? EventId { get; set; }

        [JsonPropertyName("seq")]
        public int Seq { get; set; }

        [JsonPropertyName("timestamp")]
        public double Timestamp { get; set; }

        [JsonPropertyName("event_type")]
        public string? EventType { get; set; }

        [JsonPropertyName("committed_text")]
        public string? CommittedText { get; set; }

        [JsonPropertyName("provisional_text")]
        public string? ProvisionalText { get; set; }

        [JsonPropertyName("tts_commit_delta")]
        public string? TtsCommitDelta { get; set; }

        [JsonPropertyName("emotion_hint")]
        public string? EmotionHint { get; set; }

        [JsonPropertyName("persona_id")]
        public string? PersonaId { get; set; }

        [JsonPropertyName("utterance_id")]
        public string? UtteranceId { get; set; }

        [JsonPropertyName("chunk_index")]
        public int? ChunkIndex { get; set; }

        [JsonPropertyName("is_final_chunk")]
        public bool? IsFinalChunk { get; set; }

        [JsonPropertyName("audio_meta")]
        public RawLipSyncAudioMetaDto? AudioMeta { get; set; }

        [JsonPropertyName("job_id")]
        public string? JobId { get; set; }

        [JsonPropertyName("job_meta")]
        public JsonElement? JobMeta { get; set; }
    }

    private sealed class RawModIntrospectionItemDto
    {
        [JsonPropertyName("mod_id")]
        public string? ModId { get; set; }

        [JsonPropertyName("display_name")]
        public string? DisplayName { get; set; }

        [JsonPropertyName("mod_kind")]
        public string? ModKind { get; set; }

        [JsonPropertyName("version")]
        public string? Version { get; set; }

        [JsonPropertyName("override_mode")]
        public string? OverrideMode { get; set; }

        [JsonPropertyName("active")]
        public bool Active { get; set; }

        [JsonPropertyName("pinned")]
        public bool Pinned { get; set; }

        [JsonPropertyName("source")]
        public string? Source { get; set; }

        [JsonPropertyName("dialogue_bank_mode")]
        public string? DialogueBankMode { get; set; }

        [JsonPropertyName("pure_data_verified")]
        public bool PureDataVerified { get; set; }
    }

    private sealed class RawModIntrospectionDto
    {
        [JsonPropertyName("profile")]
        public string? Profile { get; set; }

        [JsonPropertyName("persona")]
        public string? Persona { get; set; }

        [JsonPropertyName("total")]
        public int Total { get; set; }

        [JsonPropertyName("mods")]
        public List<RawModIntrospectionItemDto>? Mods { get; set; }
    }
}
