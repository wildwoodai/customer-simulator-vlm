import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";

export interface DaemonHealth {
  running: boolean;
  endpoint: string;
  engine: "local-mlx-customervlm" | "remote-endpoint" | "isolated-subagent-fallback";
  modelId?: string;
  adapterPath?: string | null;
  kidsAdapterPath?: string | null;
  kidsAdapterAvailable?: boolean;
  activeProfile?: string;
  modelLoaded?: boolean;
  sitAlignEnabled?: boolean;
  device?: string;
  hint?: string;
}

export interface ActorStepRequest {
  sessionId: string;
  personaMemory: string;
  missionGoal: string;
  screenshotPath?: string;
  turnPrompt?: string;
  comprehensionProbe?: string;
  patienceBudget?: number;
  readingDepth?: string;
  history?: Array<{ role: "observer" | "actor"; text: string }>;
  seed?: number;
  useSitAlign?: boolean;
  currentUrl?: string;
  allowEmail?: boolean;
  approvedEmails?: string[];
  allowedHosts?: string[];
  actorProfile?: "adult" | "child";
}

export interface ActorStepResponse {
  latentState: string;
  thinkAloud: string;
  nextAction: string;
  mentalModel?: string;
  seqRating?: number;
  sitAlignStats?: {
    candidatesEvaluated: number;
    selectedIndex: number;
    selectedScore: number;
    threshold: number;
    suppressedTokensCount: number;
    satisficedEarly: boolean;
  };
  latencyMs: number;
  modelId: string;
  adapterPath?: string | null;
}

export interface ActorSusResponse {
  susItems: number[];
  computedSus: number;
  wouldBuy: "yes" | "maybe" | "not-yet";
  valueVsHassle: string;
  verdict: string;
  latencyMs: number;
}

export interface CriticScoreResponse {
  grade: "PASS" | "WARN" | "FAIL";
  naturalnessScore: number;
  flaggedNotes: Array<{ id: string; reason: string }>;
  summary: string;
}

const DEFAULT_ENDPOINT = "http://127.0.0.1:8787";

export function getModelEndpoint(): string {
  return (process.env.CS_MODEL_URL || DEFAULT_ENDPOINT).replace(/\/+$/, "");
}

function isLocalEndpoint(url: string): boolean {
  return /^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/i.test(url);
}

async function fetchJson<T>(
  url: string,
  init: RequestInit = {},
  timeoutMs = 5000,
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(init.headers || {}),
      },
    });
    if (!res.ok) {
      const body = await res.text().catch(() => "");
      throw new Error(`HTTP ${res.status}: ${body.slice(0, 400)}`);
    }
    return (await res.json()) as T;
  } finally {
    clearTimeout(timer);
  }
}

export async function checkDaemonHealth(modelDir: string): Promise<DaemonHealth> {
  const endpoint = getModelEndpoint();
  const isLocal = isLocalEndpoint(endpoint);
  try {
    const data = await fetchJson<{
      status: string;
      model_id?: string;
      adapter_path?: string | null;
      kids_adapter_path?: string | null;
      kids_adapter_available?: boolean;
      active_profile?: string;
      model_loaded?: boolean;
      sit_align_enabled?: boolean;
      device?: string;
    }>(`${endpoint}/health`, { method: "GET" }, 1800);

    return {
      running: data.status === "ok",
      endpoint,
      engine: isLocal ? "local-mlx-customervlm" : "remote-endpoint",
      modelId: data.model_id,
      adapterPath: data.adapter_path ?? null,
      kidsAdapterPath: data.kids_adapter_path ?? null,
      kidsAdapterAvailable: Boolean(data.kids_adapter_available),
      activeProfile: data.active_profile || "adult",
      modelLoaded: Boolean(data.model_loaded),
      sitAlignEnabled: Boolean(data.sit_align_enabled),
      device: data.device || "apple-silicon-mlx",
    };
  } catch {
    const venvPython = path.join(modelDir, ".venv", "bin", "python");
    const hasVenv = fs.existsSync(venvPython);
    return {
      running: false,
      endpoint,
      engine: "isolated-subagent-fallback",
      hint: hasVenv
        ? "Local MLX environment is ready; call cs_model_status(autoStart=true) or click Start Local Model in the dashboard."
        : `Local MLX CustomerVLM not initialized yet. Run: cd "${modelDir}" && uv sync (falls back seamlessly to isolated customer-actor subagent until installed).`,
    };
  }
}

export async function ensureDaemonRunning(
  modelDir: string,
  dataDir: string,
  autoStart = true,
): Promise<DaemonHealth> {
  const initial = await checkDaemonHealth(modelDir);
  if (initial.running || !autoStart) return initial;

  const endpoint = getModelEndpoint();
  if (!isLocalEndpoint(endpoint)) return initial;

  const venvPython = path.join(modelDir, ".venv", "bin", "python");
  if (!fs.existsSync(venvPython)) {
    return initial;
  }

  const parsed = new URL(endpoint);
  const port = parsed.port || "8787";
  fs.mkdirSync(dataDir, { recursive: true });
  const logFile = path.join(dataDir, "customerlm-daemon.log");
  const outFd = fs.openSync(logFile, "a");

  const child = spawn(
    venvPython,
    ["-m", "customerlm.server", "--host", "127.0.0.1", "--port", port],
    {
      cwd: modelDir,
      detached: true,
      stdio: ["ignore", outFd, outFd],
      env: {
        ...process.env,
        PYTHONUNBUFFERED: "1",
      },
    },
  );
  child.unref();
  fs.closeSync(outFd);

  // Poll up to 10s for FastAPI server startup (weights load lazily on first inference or warmup)
  const deadline = Date.now() + 10_000;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 400));
    const h = await checkDaemonHealth(modelDir);
    if (h.running) return h;
  }
  return {
    ...(await checkDaemonHealth(modelDir)),
    hint: `Spawned local CustomerVLM daemon (logs: ${logFile}), still starting up — retry in a few seconds.`,
  };
}

export async function warmupDaemon(): Promise<{ status: string; model_id?: string; latency_ms?: number }> {
  const endpoint = getModelEndpoint();
  return fetchJson(`${endpoint}/v1/warmup`, { method: "POST", body: "{}" }, 180_000);
}

export async function callActorStep(req: ActorStepRequest): Promise<ActorStepResponse> {
  const endpoint = getModelEndpoint();
  const payload = {
    session_id: req.sessionId,
    persona_memory: req.personaMemory,
    mission_goal: req.missionGoal,
    screenshot_path: req.screenshotPath || null,
    turn_prompt: req.turnPrompt || null,
    comprehension_probe: req.comprehensionProbe || null,
    patience_budget: req.patienceBudget ?? 70,
    reading_depth: req.readingDepth || "low",
    history: req.history || [],
    seed: req.seed ?? null,
    use_sit_align: req.useSitAlign ?? true,
    current_url: req.currentUrl || null,
    allow_email: Boolean(req.allowEmail),
    approved_emails: req.approvedEmails || [],
    allowed_hosts: req.allowedHosts || [],
    actor_profile: req.actorProfile || "adult",
  };
  const raw = await fetchJson<{
    latent_state: string;
    think_aloud: string;
    next_action: string;
    mental_model?: string | null;
    seq_rating?: number | null;
    sit_align_stats?: {
      candidates_evaluated: number;
      selected_index: number;
      selected_score: number;
      threshold: number;
      suppressed_tokens_count: number;
      satisficed_early: boolean;
    } | null;
    latency_ms: number;
    model_id: string;
    adapter_path?: string | null;
  }>(`${endpoint}/v1/actor/step`, { method: "POST", body: JSON.stringify(payload) }, 180_000);

  return {
    latentState: raw.latent_state,
    thinkAloud: raw.think_aloud,
    nextAction: raw.next_action,
    mentalModel: raw.mental_model || undefined,
    seqRating: raw.seq_rating ?? undefined,
    sitAlignStats: raw.sit_align_stats
      ? {
          candidatesEvaluated: raw.sit_align_stats.candidates_evaluated,
          selectedIndex: raw.sit_align_stats.selected_index,
          selectedScore: raw.sit_align_stats.selected_score,
          threshold: raw.sit_align_stats.threshold,
          suppressedTokensCount: raw.sit_align_stats.suppressed_tokens_count,
          satisficedEarly: raw.sit_align_stats.satisficed_early,
        }
      : undefined,
    latencyMs: raw.latency_ms,
    modelId: raw.model_id,
    adapterPath: raw.adapter_path ?? null,
  };
}

export async function callActorSus(
  sessionId: string,
  personaMemory: string,
  history: Array<{ role: "observer" | "actor"; text: string }>,
): Promise<ActorSusResponse> {
  const endpoint = getModelEndpoint();
  const raw = await fetchJson<{
    sus_items: number[];
    computed_sus: number;
    would_buy: "yes" | "maybe" | "not-yet";
    value_vs_hassle: string;
    verdict: string;
    latency_ms: number;
  }>(
    `${endpoint}/v1/actor/sus`,
    {
      method: "POST",
      body: JSON.stringify({
        session_id: sessionId,
        persona_memory: personaMemory,
        history,
      }),
    },
    120_000,
  );
  return {
    susItems: raw.sus_items,
    computedSus: raw.computed_sus,
    wouldBuy: raw.would_buy,
    valueVsHassle: raw.value_vs_hassle,
    verdict: raw.verdict,
    latencyMs: raw.latency_ms,
  };
}

export async function callCriticScore(notesMarkdown: string): Promise<CriticScoreResponse> {
  const endpoint = getModelEndpoint();
  const raw = await fetchJson<{
    grade: "PASS" | "WARN" | "FAIL";
    naturalness_score: number;
    flagged_notes: Array<{ id: string; reason: string }>;
    summary: string;
  }>(
    `${endpoint}/v1/critic/score`,
    {
      method: "POST",
      body: JSON.stringify({ notes_markdown: notesMarkdown }),
    },
    60_000,
  );
  return {
    grade: raw.grade,
    naturalnessScore: raw.naturalness_score,
    flaggedNotes: raw.flagged_notes || [],
    summary: raw.summary,
  };
}
