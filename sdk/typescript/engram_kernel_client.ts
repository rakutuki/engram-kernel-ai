/**
 * engram-kernel-ai TypeScript / JavaScript Single-File Client SDK v1.0
 *
 * Zero external dependencies — relies strictly on standard Web Fetch API (`fetch`,
 * `ReadableStream`, `TextDecoder`, `AbortSignal`). Works directly in Node.js 18+/22+,
 * Deno, Bun, and modern TypeScript applications.
 *
 * Supported capabilities (v0.15.0 / SDK v1):
 * - `:18080` (resident micro-daemon) & `:18088` (isolated game launcher) endpoints
 * - `--startup-nonce` ownership handshake (`getHealth`, `verifyStartupNonce`)
 * - `X-Engram-Priority` (`P0`/`P1`/`P2`) & `X-Engram-NPC-ID` request headers
 * - `roleplay_world` response metadata (`[mood]`, `dialogue_source`, `dialogue_bank_mode`)
 * - 50 Hz lip-sync & HUD SSE stream subscription (`streamHudEvents` on `GET /v1/hud/events`)
 * - Track C Async Dual-Brain job tickets (`/v1/jobs/*`) & Turn-Taking Gate control
 * - Mod management & pure-data introspection (`/v1/mods/*`)
 */

export const DEFAULT_DAEMON_URL = "http://127.0.0.1:18080";
export const DEFAULT_GAME_LAUNCHER_URL = "http://127.0.0.1:18088";
export const EXPECTED_SERVICE_ID = "engram-kernel-ai";

export type EngramPriority = "p0" | "p1" | "p2";
export type DialogueBankMode = "auto" | "hybrid_bank_first" | "anchor_only" | "off";
export type PresenceMode = "active" | "quiet" | "strict_silence";
export type WorkerLane = "auto" | "lan_worker" | "local_igpu" | "npu_p2_slice" | "ssd_deep_vault";
export type AsyncJobState = "queued" | "running_step" | "completed" | "failed" | "cancelled";

export class EngramKernelApiError extends Error {
  public readonly statusCode: number;
  public readonly errorCode: string;
  public readonly rawBody: string | null;

  constructor(statusCode: number, errorCode: string, message: string, rawBody: string | null = null) {
    super(`engram-kernel-ai API error (HTTP ${statusCode}, ${errorCode}): ${message}`);
    this.name = "EngramKernelApiError";
    this.statusCode = statusCode;
    this.errorCode = errorCode || "http_error";
    this.rawBody = rawBody;
  }
}

export class StartupNonceMismatchError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "StartupNonceMismatchError";
  }
}

export interface HealthResponse {
  status: string;
  startupPhase: string;
  ready: boolean;
  serviceId: string;
  startupNonce: string | null;
  modelId: string;
  device: string;
  raw: Record<string, unknown>;
}

export interface RoleplayMetadata {
  modKind: string | null;
  roleplayModId: string | null;
  rpSubroute: string | null;
  dialogueSource: string | null;
  dialogueBankMode: string | null;
  moodTag: string | null;
  beatMoodTags: string[];
  matchedTopicId: string | null;
}

export interface ChatOptions {
  userPrompt: string;
  persona?: string;
  profile?: string;
  systemPrompt?: string;
  model?: string;
  priority?: EngramPriority;
  npcId?: string;
  dialogueBankMode?: DialogueBankMode;
  asyncJob?: boolean;
  autoAsyncTriage?: boolean;
  workerLane?: WorkerLane;
  signal?: AbortSignal;
}

export interface ChatResponse {
  id: string;
  model: string;
  content: string;
  finishReason: string;
  action: string;
  gatewayRoute: string;
  fsmSteps: number;
  l1EngramHits: number;
  l2ChunksUsed: string[];
  usedVerifiedL2Cache: boolean;
  delegatedWorkerId: string | null;
  turnWallMs: number;
  ttftMs: number;
  tpotMs: number;
  throughputTokS: number;
  tokensGenerated: number;
  profile: string;
  persona: string;
  roleplay: RoleplayMetadata;
  asyncJobId: string | null;
  ackLatencyMs: number | null;
  workerLane: string | null;
  jobBlockingMs: number | null;
  raw: Record<string, unknown>;
}

export interface VisemePeak {
  tMs: number;
  level: number;
  viseme: string;
}

export interface LipSyncAudioMeta {
  durationMs: number;
  sampleRate: number;
  peakDbfs: number;
  activeRatio: number;
  rmsEnvelope50hz: number[];
  visemePeaks: VisemePeak[];
}

export interface HudEvent {
  eventId: string;
  seq: number;
  timestamp: number;
  eventType: string;
  committedText: string;
  provisionalText: string;
  ttsCommitDelta: string;
  emotionHint: string;
  personaId: string;
  utteranceId: string | null;
  chunkIndex: number | null;
  isFinalChunk: boolean | null;
  audioMeta: LipSyncAudioMeta | null;
  jobId: string | null;
  jobMeta: Record<string, unknown> | null;
  raw: Record<string, unknown>;
}

export interface TurnTakingGateState {
  vadSpeaking: boolean;
  ttsPlaying: boolean;
  presenceMode: PresenceMode | string;
  minSilenceGapSec: number;
  canSpeakNow: boolean;
  collisionCount: number;
  spokenDeliveries: number;
  hudOnlyDeliveries: number;
  heldEvaluations: number;
}

export interface AsyncJobTicket {
  jobId: string;
  title: string;
  queryScrubbed: string;
  state: AsyncJobState | string;
  ackText: string;
  ackLatencyMs: number;
  workerLane: string;
  workerId: string | null;
  personaId: string;
  npcId: string;
  currentStep: string;
  progressPct: number;
  resultSummary: string;
  resultDetail: string;
  errorMessage: string | null;
  notificationState: string;
  holdReason: string | null;
  spokenDelivered: boolean;
  hudCardDelivered: boolean;
  delegationHops: number;
  raw: Record<string, unknown>;
}

export interface JobNotification {
  jobId: string;
  title: string;
  state: string;
  workerLane: string;
  deliveryMode: string;
  spokenAllowed: boolean;
  spokenSuppressed: boolean;
  holdReason: string | null;
  spokenText: string;
  summary: string;
  detail: string;
  deliveredTs: number;
}

export interface JobNotificationsResponse {
  deliveredCount: number;
  heldCount: number;
  notifications: JobNotification[];
  heldJobs: Record<string, unknown>[];
  turnTakingGate: TurnTakingGateState;
}

export interface SubmitJobOptions {
  query: string;
  title?: string;
  workerLane?: WorkerLane;
  persona?: string;
  npcId?: string;
  metadata?: Record<string, unknown>;
  signal?: AbortSignal;
}

export interface TurnTakingUpdateOptions {
  vadSpeaking?: boolean;
  ttsPlaying?: boolean;
  presenceMode?: PresenceMode;
  minSilenceGapSec?: number;
  speechEndedNow?: boolean;
  flush?: boolean;
  signal?: AbortSignal;
}

export interface HudStreamOptions {
  replay?: number;
  maxEvents?: number;
  timeoutSec?: number;
  signal?: AbortSignal;
}

export interface ClientConfig {
  baseUrl?: string;
  expectedStartupNonce?: string;
  fetchImpl?: typeof fetch;
}

const MOOD_TAG_RE = /^\s*\[([a-zA-Z][a-zA-Z0-9_-]{0,23})\]/;
const RESERVED_JOB_IDS = new Set(["turn_taking", "ready_notifications"]);

function validateJobId(jobId: string): string {
  const cleaned = (jobId ?? "").trim();
  if (!cleaned || cleaned.includes("/") || cleaned.includes("\\") || RESERVED_JOB_IDS.has(cleaned)) {
    throw new Error(`Invalid jobId: '${jobId}'`);
  }
  return cleaned;
}

function extractJobObject(raw: Record<string, unknown>, context: string): Record<string, unknown> {
  const nested = asRecord(raw.job);
  if (typeof nested.job_id === "string" && nested.job_id.trim()) {
    return nested;
  }
  if (typeof raw.job_id === "string" && raw.job_id.trim()) {
    return raw;
  }
  throw new EngramKernelApiError(500, "invalid_job_response", `Daemon response for ${context} did not contain a valid job ticket`);
}

export function extractMoodTag(content: string): string | null {
  if (!content) return null;
  const m = MOOD_TAG_RE.exec(content);
  return m ? m[1].toLowerCase() : null;
}

function asRecord(v: unknown): Record<string, unknown> {
  return v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
}

function asStr(v: unknown, fallback = ""): string {
  return typeof v === "string" ? v : v == null ? fallback : String(v);
}

function asOptStr(v: unknown): string | null {
  if (v === null || v === undefined) return null;
  const s = String(v);
  return s.length > 0 ? s : null;
}

function asNum(v: unknown, fallback = 0): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function parseTurnTaking(rawInput: unknown): TurnTakingGateState {
  const d = asRecord(rawInput);
  return {
    vadSpeaking: Boolean(d.vad_speaking),
    ttsPlaying: Boolean(d.tts_playing),
    presenceMode: asStr(d.presence_mode, "active"),
    minSilenceGapSec: asNum(d.min_silence_gap_sec, 0),
    canSpeakNow: d.can_speak_now === undefined ? true : Boolean(d.can_speak_now),
    collisionCount: asNum(d.collision_count, 0),
    spokenDeliveries: asNum(d.spoken_deliveries, 0),
    hudOnlyDeliveries: asNum(d.hud_only_deliveries, 0),
    heldEvaluations: asNum(d.held_evaluations, 0),
  };
}

function parseJobTicket(rawInput: unknown): AsyncJobTicket {
  const d = asRecord(rawInput);
  return {
    jobId: asStr(d.job_id),
    title: asStr(d.title),
    queryScrubbed: asStr(d.query_scrubbed),
    state: asStr(d.state, "queued"),
    ackText: asStr(d.ack_text),
    ackLatencyMs: asNum(d.ack_latency_ms, 0),
    workerLane: asStr(d.worker_lane),
    workerId: asOptStr(d.worker_id),
    personaId: asStr(d.persona_id),
    npcId: asStr(d.npc_id, "default"),
    currentStep: asStr(d.current_step),
    progressPct: asNum(d.progress_pct, 0),
    resultSummary: asStr(d.result_summary),
    resultDetail: asStr(d.result_detail),
    errorMessage: asOptStr(d.error_message),
    notificationState: asStr(d.notification_state, "pending"),
    holdReason: asOptStr(d.hold_reason),
    spokenDelivered: Boolean(d.spoken_delivered),
    hudCardDelivered: Boolean(d.hud_card_delivered),
    delegationHops: asNum(d.delegation_hops, 1),
    raw: d,
  };
}

function parseLipSync(rawInput: unknown): LipSyncAudioMeta | null {
  if (!rawInput || typeof rawInput !== "object" || Array.isArray(rawInput)) {
    return null;
  }
  const d = rawInput as Record<string, unknown>;
  const rmsRaw = Array.isArray(d.rms_envelope_50hz) ? d.rms_envelope_50hz : [];
  const peaksRaw = Array.isArray(d.viseme_peaks) ? d.viseme_peaks : [];
  return {
    durationMs: asNum(d.duration_ms, 0),
    sampleRate: asNum(d.sample_rate, 0),
    peakDbfs: asNum(d.peak_dbfs, -120),
    activeRatio: asNum(d.active_ratio, 0),
    rmsEnvelope50hz: rmsRaw.map((v) => asNum(v, 0)),
    visemePeaks: peaksRaw.map((p) => {
      const pr = asRecord(p);
      return {
        tMs: asNum(pr.t_ms, 0),
        level: asNum(pr.level, 0),
        viseme: asStr(pr.viseme, "sil"),
      };
    }),
  };
}

function parseHudEvent(rawInput: unknown): HudEvent {
  const d = asRecord(rawInput);
  return {
    eventId: asStr(d.event_id),
    seq: asNum(d.seq, 0),
    timestamp: asNum(d.timestamp, 0),
    eventType: asStr(d.event_type, "overlay"),
    committedText: asStr(d.committed_text),
    provisionalText: asStr(d.provisional_text),
    ttsCommitDelta: asStr(d.tts_commit_delta),
    emotionHint: asStr(d.emotion_hint, "neutral"),
    personaId: asStr(d.persona_id),
    utteranceId: asOptStr(d.utterance_id),
    chunkIndex: d.chunk_index === undefined || d.chunk_index === null ? null : asNum(d.chunk_index, 0),
    isFinalChunk: d.is_final_chunk === undefined || d.is_final_chunk === null ? null : Boolean(d.is_final_chunk),
    audioMeta: parseLipSync(d.audio_meta),
    jobId: asOptStr(d.job_id),
    jobMeta: d.job_meta && typeof d.job_meta === "object" && !Array.isArray(d.job_meta) ? (d.job_meta as Record<string, unknown>) : null,
    raw: d,
  };
}

export class EngramKernelClient {
  public readonly baseUrl: string;
  public readonly expectedStartupNonce?: string;
  private readonly _fetch: typeof fetch;

  constructor(config: ClientConfig | string = {}) {
    const cfg: ClientConfig = typeof config === "string" ? { baseUrl: config } : config;
    const rawUrl = (cfg.baseUrl ?? DEFAULT_DAEMON_URL).trim().replace(/\/+$/, "");
    let parsed: URL;
    try {
      parsed = new URL(rawUrl);
    } catch {
      throw new Error(`Invalid HTTP/HTTPS daemon URL: ${rawUrl}`);
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error(`Invalid HTTP/HTTPS daemon URL: ${rawUrl}`);
    }
    this.baseUrl = rawUrl;
    this.expectedStartupNonce = cfg.expectedStartupNonce;
    this._fetch = cfg.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }

  private async requestJson(
    method: "GET" | "POST",
    path: string,
    opts: {
      body?: Record<string, unknown>;
      headers?: Record<string, string>;
      query?: Record<string, string | number | boolean | undefined>;
      signal?: AbortSignal;
    } = {},
  ): Promise<Record<string, unknown>> {
    const url = new URL(`${this.baseUrl}${path}`);
    if (opts.query) {
      for (const [k, v] of Object.entries(opts.query)) {
        if (v !== undefined) {
          url.searchParams.set(k, String(v));
        }
      }
    }
    const headers: Record<string, string> = {
      Accept: "application/json",
      ...(opts.headers ?? {}),
    };
    let bodyStr: string | undefined;
    if (method === "POST") {
      bodyStr = JSON.stringify(opts.body ?? {});
      headers["Content-Type"] = "application/json";
    }
    const resp = await this._fetch(url.toString(), {
      method,
      headers,
      body: bodyStr,
      signal: opts.signal,
    });
    const text = await resp.text();
    if (!resp.ok) {
      let errCode = "http_error";
      let errMsg = text || `HTTP ${resp.status}`;
      try {
        const parsedErr = asRecord(JSON.parse(text));
        if (typeof parsedErr.error === "string" && parsedErr.error) errCode = parsedErr.error;
        if (typeof parsedErr.message === "string" && parsedErr.message) errMsg = parsedErr.message;
      } catch {
        // Keep raw body text
      }
      throw new EngramKernelApiError(resp.status, errCode, errMsg, text);
    }
    const parsed = JSON.parse(text);
    return asRecord(parsed);
  }

  async getHealth(signal?: AbortSignal): Promise<HealthResponse> {
    const raw = await this.requestJson("GET", "/health", { signal });
    const phase = asStr(raw.startup_phase ?? raw.status, "unknown");
    return {
      status: asStr(raw.status, "unknown"),
      startupPhase: phase,
      ready: raw.ready !== undefined ? Boolean(raw.ready) : phase === "ready" || raw.status === "ok",
      serviceId: asStr(raw.service_id),
      startupNonce: asOptStr(raw.startup_nonce),
      modelId: asStr(raw.model_id),
      device: asStr(raw.device),
      raw,
    };
  }

  async verifyStartupNonce(expectedNonce?: string, signal?: AbortSignal): Promise<HealthResponse> {
    const target = expectedNonce ?? this.expectedStartupNonce;
    if (!target || !target.trim()) {
      throw new Error("expectedNonce must be non-empty");
    }
    const health = await this.getHealth(signal);
    if (health.serviceId !== EXPECTED_SERVICE_ID) {
      throw new StartupNonceMismatchError(
        `Unexpected service_id '${health.serviceId}'; expected '${EXPECTED_SERVICE_ID}'`,
      );
    }
    if (health.startupNonce !== target) {
      throw new StartupNonceMismatchError(
        `startup_nonce mismatch: expected '${target}', got '${health.startupNonce ?? ""}'`,
      );
    }
    return health;
  }

  async getStatus(signal?: AbortSignal): Promise<Record<string, unknown>> {
    return this.requestJson("GET", "/v1/status", { signal });
  }

  async chat(options: ChatOptions): Promise<ChatResponse> {
    const prompt = (options.userPrompt ?? "").trim();
    if (!prompt) {
      throw new Error("userPrompt must be non-empty");
    }
    const messages: Array<{ role: string; content: string }> = [];
    if (options.systemPrompt && options.systemPrompt.trim()) {
      messages.push({ role: "system", content: options.systemPrompt });
    }
    messages.push({ role: "user", content: prompt });

    const body: Record<string, unknown> = { messages };
    if (options.persona) body.persona = options.persona;
    if (options.profile) body.profile = options.profile;
    if (options.model) body.model = options.model;
    if (options.dialogueBankMode) body.dialogue_bank_mode = options.dialogueBankMode;
    if (options.asyncJob) body.async_job = true;
    if (options.autoAsyncTriage) body.auto_async_triage = true;
    if (options.workerLane) body.worker_lane = options.workerLane;

    const headers: Record<string, string> = {};
    if (options.priority) {
      headers["X-Engram-Priority"] = options.priority;
      body.priority = options.priority;
    }
    if (options.npcId && options.npcId.trim()) {
      headers["X-Engram-NPC-ID"] = options.npcId.trim();
      body.npc_id = options.npcId.trim();
    }

    const raw = await this.requestJson("POST", "/v1/chat/completions", {
      body,
      headers,
      signal: options.signal,
    });
    const choices = Array.isArray(raw.choices) ? raw.choices : [];
    const first = asRecord(choices[0]);
    const msg = asRecord(first.message);
    const content = asStr(msg.content);
    const meta = asRecord(raw.ek_meta);
    const san = asRecord(meta.sanitize_meta);

    const moodTag = asOptStr(san.mood_tag)?.toLowerCase() ?? extractMoodTag(content);
    const beatMoodTags = Array.isArray(san.beat_mood_tags)
      ? san.beat_mood_tags.map((b) => asStr(b).toLowerCase())
      : [];

    return {
      id: asStr(raw.id),
      model: asStr(raw.model),
      content,
      finishReason: asStr(first.finish_reason),
      action: asStr(meta.action),
      gatewayRoute: asStr(meta.gateway_route),
      fsmSteps: asNum(meta.fsm_steps, 0),
      l1EngramHits: asNum(meta.l1_engram_hits, 0),
      l2ChunksUsed: Array.isArray(meta.l2_chunks_used) ? meta.l2_chunks_used.map((c) => asStr(c)) : [],
      usedVerifiedL2Cache: Boolean(meta.used_verified_l2_cache),
      delegatedWorkerId: asOptStr(meta.delegated_worker_id),
      turnWallMs: asNum(meta.turn_wall_ms, 0),
      ttftMs: asNum(meta.ttft_ms, 0),
      tpotMs: asNum(meta.tpot_ms, 0),
      throughputTokS: asNum(meta.throughput_tok_s, 0),
      tokensGenerated: asNum(meta.tokens_generated, 0),
      profile: asStr(meta.profile),
      persona: asStr(meta.persona),
      roleplay: {
        modKind: asOptStr(meta.mod_kind),
        roleplayModId: asOptStr(meta.roleplay_mod_id),
        rpSubroute: asOptStr(meta.rp_subroute),
        dialogueSource: asOptStr(meta.dialogue_source),
        dialogueBankMode: asOptStr(meta.dialogue_bank_mode),
        moodTag,
        beatMoodTags,
        matchedTopicId: asOptStr(meta.matched_topic_id),
      },
      asyncJobId: asOptStr(meta.async_job_id),
      ackLatencyMs: meta.ack_latency_ms === undefined || meta.ack_latency_ms === null ? null : asNum(meta.ack_latency_ms),
      workerLane: asOptStr(meta.worker_lane),
      jobBlockingMs: meta.job_blocking_ms === undefined || meta.job_blocking_ms === null ? null : asNum(meta.job_blocking_ms),
      raw,
    };
  }

  async submitJob(options: SubmitJobOptions): Promise<AsyncJobTicket> {
    const cleanedQuery = (options.query ?? "").trim();
    if (!cleanedQuery) {
      throw new Error("query must be non-empty");
    }
    const body: Record<string, unknown> = { query: cleanedQuery };
    if (options.title !== undefined) body.title = options.title;
    if (options.workerLane !== undefined) body.worker_lane = options.workerLane;
    if (options.persona !== undefined) body.persona = options.persona;
    if (options.metadata !== undefined) body.metadata = options.metadata;
    const headers: Record<string, string> = {};
    if (options.npcId && options.npcId.trim()) {
      headers["X-Engram-NPC-ID"] = options.npcId.trim();
      body.npc_id = options.npcId.trim();
    }
    const raw = await this.requestJson("POST", "/v1/jobs", { body, headers, signal: options.signal });
    return parseJobTicket(extractJobObject(raw, "POST /v1/jobs"));
  }

  async listJobs(
    options: { state?: AsyncJobState; limit?: number; signal?: AbortSignal } = {},
  ): Promise<{ jobs: AsyncJobTicket[]; turnTakingGate: TurnTakingGateState }> {
    const raw = await this.requestJson("GET", "/v1/jobs", {
      query: { state: options.state, limit: options.limit ?? 50 },
      signal: options.signal,
    });
    const arr = Array.isArray(raw.jobs) ? raw.jobs : [];
    return {
      jobs: arr.map((j) => parseJobTicket(j)),
      turnTakingGate: parseTurnTaking(raw.turn_taking_gate),
    };
  }

  async getJob(jobId: string, signal?: AbortSignal): Promise<AsyncJobTicket> {
    const jid = encodeURIComponent(validateJobId(jobId));
    const raw = await this.requestJson("GET", `/v1/jobs/${jid}`, { signal });
    return parseJobTicket(extractJobObject(raw, `GET /v1/jobs/${jid}`));
  }

  async cancelJob(jobId: string, signal?: AbortSignal): Promise<AsyncJobTicket> {
    const jid = encodeURIComponent(validateJobId(jobId));
    const raw = await this.requestJson("POST", `/v1/jobs/${jid}/cancel`, {
      body: {},
      signal,
    });
    return parseJobTicket(extractJobObject(raw, `POST /v1/jobs/${jid}/cancel`));
  }

  async getReadyNotifications(
    options: { flush?: boolean; consume?: boolean; signal?: AbortSignal } = {},
  ): Promise<JobNotificationsResponse> {
    const raw = await this.requestJson("GET", "/v1/jobs/ready_notifications", {
      query: {
        flush: options.flush === false ? 0 : 1,
        consume: options.consume ? 1 : 0,
      },
      signal: options.signal,
    });
    const arr = Array.isArray(raw.notifications) ? raw.notifications : [];
    const held = Array.isArray(raw.held_jobs) ? raw.held_jobs.map((h) => asRecord(h)) : [];
    return {
      deliveredCount: asNum(raw.delivered_count, arr.length),
      heldCount: asNum(raw.held_count, held.length),
      notifications: arr.map((n) => {
        const d = asRecord(n);
        return {
          jobId: asStr(d.job_id),
          title: asStr(d.title),
          state: asStr(d.state),
          workerLane: asStr(d.worker_lane),
          deliveryMode: asStr(d.delivery_mode),
          spokenAllowed: Boolean(d.spoken_allowed),
          spokenSuppressed: Boolean(d.spoken_suppressed),
          holdReason: asOptStr(d.hold_reason),
          spokenText: asStr(d.spoken_text),
          summary: asStr(d.summary),
          detail: asStr(d.detail),
          deliveredTs: asNum(d.delivered_ts, 0),
        };
      }),
      heldJobs: held,
      turnTakingGate: parseTurnTaking(raw.turn_taking_gate),
    };
  }

  async getTurnTakingState(signal?: AbortSignal): Promise<TurnTakingGateState> {
    const raw = await this.requestJson("GET", "/v1/jobs/turn_taking", { signal });
    return parseTurnTaking(raw.turn_taking_gate);
  }

  async updateTurnTakingState(options: TurnTakingUpdateOptions): Promise<Record<string, unknown>> {
    const body: Record<string, unknown> = {
      speech_ended_now: Boolean(options.speechEndedNow ?? false),
      flush: options.flush === false ? false : true,
    };
    if (options.vadSpeaking !== undefined) body.vad_speaking = options.vadSpeaking;
    if (options.ttsPlaying !== undefined) body.tts_playing = options.ttsPlaying;
    if (options.presenceMode !== undefined) body.presence_mode = options.presenceMode;
    if (options.minSilenceGapSec !== undefined) body.min_silence_gap_sec = options.minSilenceGapSec;
    return this.requestJson("POST", "/v1/jobs/turn_taking", { body, signal: options.signal });
  }

  async waitForJob(
    jobId: string,
    options: { pollIntervalMs?: number; timeoutMs?: number; signal?: AbortSignal } = {},
  ): Promise<AsyncJobTicket> {
    const pollMs = Math.max(10, options.pollIntervalMs ?? 50);
    const deadline = Date.now() + Math.max(50, options.timeoutMs ?? 30_000);
    while (true) {
      const job = await this.getJob(jobId, options.signal);
      if (job.state === "completed" || job.state === "failed" || job.state === "cancelled") {
        return job;
      }
      if (Date.now() >= deadline) {
        throw new Error(`Timed out waiting for async job '${jobId}' (last state='${job.state}')`);
      }
      await new Promise((resolve) => setTimeout(resolve, pollMs));
    }
  }

  async *streamHudEvents(options: HudStreamOptions = {}): AsyncGenerator<HudEvent, void, unknown> {
    const url = new URL(`${this.baseUrl}/v1/hud/events`);
    url.searchParams.set("replay", String(Math.max(0, options.replay ?? 0)));
    url.searchParams.set("max_events", String(Math.max(0, options.maxEvents ?? 0)));
    url.searchParams.set("timeout_sec", String(Math.max(0, options.timeoutSec ?? 0)));

    const resp = await this._fetch(url.toString(), {
      method: "GET",
      headers: { Accept: "text/event-stream" },
      signal: options.signal,
    });
    if (!resp.ok) {
      const errText = await resp.text();
      let errCode = "sse_error";
      let errMsg = errText || `HTTP ${resp.status}`;
      try {
        const parsedErr = asRecord(JSON.parse(errText));
        if (typeof parsedErr.error === "string" && parsedErr.error) errCode = parsedErr.error;
        if (typeof parsedErr.message === "string" && parsedErr.message) errMsg = parsedErr.message;
      } catch {
        // Keep raw body text
      }
      throw new EngramKernelApiError(resp.status, errCode, errMsg, errText);
    }
    if (!resp.body) {
      return;
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let dataLines: string[] = [];

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nlIdx = buffer.indexOf("\n");
        while (nlIdx >= 0) {
          const rawLine = buffer.slice(0, nlIdx).replace(/\r$/, "");
          buffer = buffer.slice(nlIdx + 1);
          if (rawLine === "") {
            if (dataLines.length > 0) {
              const jsonText = dataLines.join("\n");
              dataLines = [];
              try {
                yield parseHudEvent(JSON.parse(jsonText));
              } catch {
                // Skip malformed frame
              }
            }
          } else if (!rawLine.startsWith(":") && rawLine.startsWith("data:")) {
            dataLines.push(rawLine.slice(5).trimStart());
          }
          nlIdx = buffer.indexOf("\n");
        }
      }
      if (dataLines.length > 0) {
        try {
          yield parseHudEvent(JSON.parse(dataLines.join("\n")));
        } catch {
          // Ignore trailing partial frame
        }
      }
    } finally {
      try {
        await reader.cancel();
      } catch {
        // Ignore stream cancellation error
      }
    }
  }

  async switchProfile(
    options: { profile?: string; persona?: string; loadOrder?: string[]; signal?: AbortSignal } = {},
  ): Promise<Record<string, unknown>> {
    const body: Record<string, unknown> = {};
    if (options.profile !== undefined) body.profile = options.profile;
    if (options.persona !== undefined) body.persona = options.persona;
    if (options.loadOrder !== undefined) body.load_order = options.loadOrder;
    return this.requestJson("POST", "/v1/mods/profile", { body, signal: options.signal });
  }

  async mountMod(modPath: string, activate = true, signal?: AbortSignal): Promise<Record<string, unknown>> {
    return this.requestJson("POST", "/v1/mods/mount", {
      body: { path: modPath, activate },
      signal,
    });
  }

  async unmountMod(modId = "*", signal?: AbortSignal): Promise<Record<string, unknown>> {
    return this.requestJson("POST", "/v1/mods/unmount", {
      body: { mod_id: modId },
      signal,
    });
  }

  async introspectMods(
    options: { modId?: string; includeShelf?: boolean; signal?: AbortSignal } = {},
  ): Promise<Record<string, unknown>> {
    return this.requestJson("GET", "/v1/mods/introspect", {
      query: {
        mod_id: options.modId,
        include_shelf: options.includeShelf === false ? 0 : 1,
      },
      signal: options.signal,
    });
  }
}
