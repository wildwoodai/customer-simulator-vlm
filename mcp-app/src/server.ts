import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import {
  callActorStep,
  callActorSus,
  callCriticScore,
  checkDaemonHealth,
  ensureDaemonRunning,
  warmupDaemon,
} from "./customerlm-client.js";
import { buildSafetyPolicy, evaluateActionSafety } from "./safety-guard.js";

const APP_URI = "ui://customer-simulator/mirror.html";
const APP_MIME = "text/html;profile=mcp-app";

function parseCliFlag(name: string, fallback: string): string {
  const prefix = `--${name}=`;
  for (let i = 0; i < process.argv.length; i += 1) {
    const arg = process.argv[i];
    if (arg.startsWith(prefix)) return arg.slice(prefix.length);
    if (arg === `--${name}` && process.argv[i + 1]) return process.argv[i + 1];
  }
  return fallback;
}

const PLUGIN_ROOT = parseCliFlag(
  "plugin-root",
  process.env.CS_PLUGIN_ROOT || path.resolve(process.cwd(), ".."),
);
const DATA_DIR = parseCliFlag(
  "data-dir",
  process.env.CS_DATA_DIR || path.join(PLUGIN_ROOT, ".data"),
);
const APP_HTML_PATH =
  process.env.CS_APP_HTML || path.join(PLUGIN_ROOT, "mcp-app", "dist", "dashboard.html");
const LEDGER_CLI =
  process.env.CS_LEDGER_CLI ||
  path.join(PLUGIN_ROOT, "skills", "customer-simulator", "scripts", "session-ledger.mjs");
const MODEL_DIR = process.env.CS_MODEL_DIR || path.join(PLUGIN_ROOT, "model");

fs.mkdirSync(DATA_DIR, { recursive: true });

interface RegistryEntry {
  sessionFile: string;
  runDir: string;
  preset: string;
  persona: string;
  targetUrl: string;
  updatedAt: string;
  abReportPath?: string;
  panelReportPath?: string;
}

interface Registry {
  activeSessionFile: string | null;
  latestAbReport: string | null;
  sessions: RegistryEntry[];
}

const REGISTRY_PATH = path.join(DATA_DIR, "registry.json");

function loadRegistry(): Registry {
  try {
    if (fs.existsSync(REGISTRY_PATH)) {
      const parsed = JSON.parse(fs.readFileSync(REGISTRY_PATH, "utf8")) as Registry;
      return {
        activeSessionFile: parsed.activeSessionFile || null,
        latestAbReport: parsed.latestAbReport || null,
        sessions: Array.isArray(parsed.sessions) ? parsed.sessions : [],
      };
    }
  } catch {
    // ignore corrupt registry
  }
  return { activeSessionFile: null, latestAbReport: null, sessions: [] };
}

function saveRegistry(reg: Registry): void {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  fs.writeFileSync(REGISTRY_PATH, `${JSON.stringify(reg, null, 2)}\n`, "utf8");
}

function registerSession(sessionFile: string, extras?: { abReportPath?: string; panelReportPath?: string }): void {
  const abs = path.resolve(sessionFile);
  if (!fs.existsSync(abs)) return;
  try {
    const data = JSON.parse(fs.readFileSync(abs, "utf8"));
    const reg = loadRegistry();
    const entry: RegistryEntry = {
      sessionFile: abs,
      runDir: path.dirname(abs),
      preset: data.preset || "custom",
      persona: data.persona || "Customer",
      targetUrl: data.targetUrl || "",
      updatedAt: data.updatedAt || new Date().toISOString(),
      abReportPath: extras?.abReportPath,
      panelReportPath: extras?.panelReportPath,
    };
    const filtered = reg.sessions.filter((s) => s.sessionFile !== abs);
    reg.sessions = [entry, ...filtered].slice(0, 30);
    reg.activeSessionFile = abs;
    if (extras?.abReportPath) reg.latestAbReport = extras.abReportPath;
    saveRegistry(reg);
  } catch {
    // non-fatal
  }
}

function runLedger(args: string[]): unknown {
  const out = execFileSync(process.execPath, [LEDGER_CLI, ...args], {
    encoding: "utf8",
    maxBuffer: 10 * 1024 * 1024,
  });
  return JSON.parse(out);
}

// Keep actor conversation history strictly isolated per session inside the MCP server
const actorHistories = new Map<string, Array<{ role: "observer" | "actor"; text: string }>>();

function readImageDataUri(imgPath: string | undefined, sessionFile: string): string | null {
  if (!imgPath) return null;
  const resolved = path.isAbsolute(imgPath)
    ? imgPath
    : path.resolve(path.dirname(sessionFile), imgPath);
  if (!fs.existsSync(resolved)) return null;
  const stat = fs.statSync(resolved);
  // Guard against oversized images (> 2.5 MB) to keep UI snappy
  if (stat.size > 2_500_000) return null;
  const ext = path.extname(resolved).toLowerCase();
  const mime =
    ext === ".jpg" || ext === ".jpeg"
      ? "image/jpeg"
      : ext === ".webp"
        ? "image/webp"
        : "image/png";
  const b64 = fs.readFileSync(resolved).toString("base64");
  return `data:${mime};base64,${b64}`;
}

function findLatestScreenshot(sessionFile: string, sessionData: any): { path: string; dataUri: string } | null {
  const notes = Array.isArray(sessionData?.notes) ? sessionData.notes : [];
  for (let i = notes.length - 1; i >= 0; i -= 1) {
    if (notes[i]?.screenshot) {
      const uri = readImageDataUri(notes[i].screenshot, sessionFile);
      if (uri) return { path: notes[i].screenshot, dataUri: uri };
    }
  }
  const shotsDir = path.join(path.dirname(sessionFile), "screenshots");
  if (fs.existsSync(shotsDir)) {
    const files = fs
      .readdirSync(shotsDir)
      .filter((f) => /\.(png|jpe?g|webp)$/i.test(f))
      .sort();
    const last = files[files.length - 1];
    if (last) {
      const full = path.join(shotsDir, last);
      const uri = readImageDataUri(full, sessionFile);
      if (uri) return { path: full, dataUri: uri };
    }
  }
  return null;
}

async function buildDashboardSnapshot(requestedSessionFile?: string, includeImage = false) {
  const reg = loadRegistry();
  const targetFile = requestedSessionFile
    ? path.resolve(requestedSessionFile)
    : reg.activeSessionFile;
  const daemon = await checkDaemonHealth(MODEL_DIR);

  let session: any = null;
  let personaMemory = "";
  let abReportMarkdown = "";
  let latestScreenshot: { path: string; dataUri: string } | null = null;

  if (targetFile && fs.existsSync(targetFile)) {
    try {
      session = JSON.parse(fs.readFileSync(targetFile, "utf8"));
      const memPath = path.join(path.dirname(targetFile), "PERSONA_MEMORY.md");
      if (fs.existsSync(memPath)) personaMemory = fs.readFileSync(memPath, "utf8");
      if (includeImage) latestScreenshot = findLatestScreenshot(targetFile, session);
    } catch {
      session = null;
    }
  }

  if (reg.latestAbReport && fs.existsSync(reg.latestAbReport)) {
    abReportMarkdown = fs.readFileSync(reg.latestAbReport, "utf8");
  }

  return {
    activeSessionFile: targetFile || null,
    sessions: reg.sessions.filter((s) => fs.existsSync(s.sessionFile)),
    daemon,
    session,
    personaMemory,
    abReportMarkdown,
    latestScreenshot,
    pluginRoot: PLUGIN_ROOT,
  };
}

const server = new McpServer({
  name: "customer-simulator",
  version: "4.2.0",
});

// 1. Register the single-file MCP App UI resource
server.registerResource(
  "Customer Simulator One-Way Mirror Dashboard",
  APP_URI,
  {
    description:
      "Interactive One-Way Mirror live view (v4.2): left pane shows the blindfolded Customer Actor's screenshot, latent state, raw think-aloud & Frustration/Trust/Value gauges; right pane shows hidden Observer telemetry, 4-category feedback filters (UI & Navigation, Copywriting, Features, Workflow X→Y→Z), live Safety Lock shield (SAFETY-NNN), mental-model probes, workarounds, realism audit & A/B diffs.",
    mimeType: APP_MIME,
    _meta: {
      ui: {
        prefersBorder: false,
      },
    },
  },
  async () => {
    const html = fs.existsSync(APP_HTML_PATH)
      ? fs.readFileSync(APP_HTML_PATH, "utf8")
      : "<!doctype html><html><body><h3>Dashboard bundle missing — run npm run build in mcp-app/</h3></body></html>";
    return {
      contents: [
        {
          uri: APP_URI,
          mimeType: APP_MIME,
          text: html,
        },
      ],
    };
  },
);

// 2. cs_open_dashboard — Entrypoint for side pane "+" menu, sidebar global view, and live updates
server.registerTool(
  "cs_open_dashboard",
  {
    title: "Customer Mirror Dashboard",
    description:
      "Open or live-refresh the Customer Simulator One-Way Mirror dashboard in the Antigravity side pane. All arguments are optional.",
    inputSchema: {
      sessionFile: z
        .string()
        .optional()
        .describe("Optional path to a session.json file to display in the mirror."),
      tab: z
        .enum(["mirror", "findings", "wayfinding", "ab"])
        .optional()
        .describe("Optional initial dashboard tab."),
    },
    _meta: {
      ui: { resourceUri: APP_URI },
      "com.google.antigravity/ui": {
        entrypoints: [
          { type: "aux_pane", title: "Customer Mirror" },
          { type: "global", title: "Customer Simulator" },
        ],
      },
    },
  },
  async (args) => {
    if (args?.sessionFile) registerSession(args.sessionFile);
    // Keep tool result compact (< 1 MiB trajectory limit); app fetches full image/state via app-only tool
    const snapshot = await buildDashboardSnapshot(args?.sessionFile, false);
    const summaryText = snapshot.session
      ? `One-Way Mirror active for "${snapshot.session.persona}" (${snapshot.session.preset}) — Frustration ${snapshot.session.meters?.taskFrustration ?? 0}/${snapshot.session.meters?.frustrationThreshold ?? 75}, Trust ${snapshot.session.meters?.trust ?? 80}/100, Engine: ${snapshot.daemon.engine}.`
      : `One-Way Mirror opened (no active session yet). Model engine: ${snapshot.daemon.engine}.`;
    return {
      content: [{ type: "text", text: summaryText }],
      structuredContent: {
        activeSessionFile: snapshot.activeSessionFile,
        initialTab: args?.tab || "mirror",
        daemon: snapshot.daemon,
        sessionSummary: snapshot.session
          ? {
              persona: snapshot.session.persona,
              preset: snapshot.session.preset,
              targetUrl: snapshot.session.targetUrl,
              meters: snapshot.session.meters,
              noteCount: (snapshot.session.notes || []).length,
            }
          : null,
      },
    };
  },
);

// 3. cs_model_status — Check/auto-start local Apple MLX CustomerVLM-7B daemon
server.registerTool(
  "cs_model_status",
  {
    title: "Check or Start Local CustomerVLM-v4.2 Daemon",
    description:
      "Check whether the local Apple MLX CustomerVLM-v4.2 (Exact QR-SVD LoRA soup + SITAlign + cognitive bounds) daemon is running. Optionally auto-starts it or warms up weights.",
    inputSchema: {
      autoStart: z
        .boolean()
        .optional()
        .describe("If true, spawn local MLX daemon automatically if .venv is installed."),
      warmup: z
        .boolean()
        .optional()
        .describe("If true, trigger model weight warmup after confirming the daemon is up."),
    },
  },
  async (args) => {
    const health = args?.autoStart
      ? await ensureDaemonRunning(MODEL_DIR, DATA_DIR, true)
      : await checkDaemonHealth(MODEL_DIR);

    let warmupInfo: unknown = null;
    if (health.running && args?.warmup) {
      warmupInfo = await warmupDaemon().catch((e) => ({ error: String(e) }));
    }
    return {
      content: [
        {
          type: "text",
          text: JSON.stringify({ health, warmup: warmupInfo }, null, 2),
        },
      ],
    };
  },
);

// 4. cs_init_session — Initialize v3.1 session ledger + ownership-blind PERSONA_MEMORY.md
server.registerTool(
  "cs_init_session",
  {
    title: "Initialize Customer Simulation Session",
    description:
      "Initialize a live Customer Simulator session directory with fail-closed safety guardrails (allowlist-only email, no payments/deletions/code edits, host lock), build the ownership-blind PERSONA_MEMORY.md card (optionally ingesting real support tickets/reviews via groundingFile), and register it with the One-Way Mirror dashboard.",
    inputSchema: {
      outDir: z.string().describe("Directory where session.json, PERSONA_MEMORY.md, and screenshots/ will be stored."),
      url: z.string().describe("Target web app URL."),
      preset: z
        .enum([
          "feedback-audit",
          "signup",
          "full-suite",
          "panel",
          "ab-test",
          "single-feature",
          "mobile-customer",
          "return-visit",
        ])
        .default("feedback-audit"),
      viewport: z.string().default("1440x900"),
      personaName: z.string().describe("Customer persona name (e.g., Maya Chen)."),
      personaRole: z.string().describe("Customer day job & archetype (e.g., Busy Solo Studio Owner - Skimmer)."),
      driver: z.enum(["chrome-devtools", "browser-subagent"]).default("browser-subagent"),
      patienceBudget: z.number().min(30).max(100).default(70),
      trust: z.number().min(20).max(100).default(80),
      value: z.number().min(0).max(100).default(50),
      variantLabel: z.string().optional(),
      domainLiteracy: z.string().optional(),
      techFluency: z.string().optional(),
      readingDepth: z.string().optional(),
      priorTools: z.string().optional(),
      switchingTrigger: z.string().optional(),
      dailyFrustrations: z.string().optional(),
      moneyAnxieties: z.string().optional(),
      groundingSummary: z.string().optional(),
      groundingFile: z.string().optional().describe("Path to real support tickets, reviews, or user transcripts."),
      allowEmail: z
        .boolean()
        .default(false)
        .describe("HARD SAFETY LOCK: Default false (all emails blocked). Set true ONLY when the user explicitly authorizes sending emails AND provides non-empty approvedEmails."),
      approvedEmails: z
        .array(z.string())
        .default([])
        .describe("Explicit allowlist of approved test recipient email addresses. Required whenever allowEmail is true; fails closed if empty."),
      allowedHosts: z
        .array(z.string())
        .default([])
        .describe("Additional allowed hostnames for browser navigation (target URL hostname is automatically added)."),
    },
  },
  async (args) => {
    const policy = buildSafetyPolicy({
      allowEmail: args.allowEmail,
      approvedEmails: args.approvedEmails,
      allowedHosts: args.allowedHosts,
      targetUrl: args.url,
    });
    if (args.allowEmail && policy.approvedEmails.length === 0) {
      throw new Error(
        "Safety policy violation: allowEmail=true requires at least one valid email address in approvedEmails (fail-closed).",
      );
    }

    const health = await checkDaemonHealth(MODEL_DIR);
    const isolationMode = health.running ? "local-mlx-customervlm" : "isolated-subagent";

    const initFlags = [
      "init",
      "--out", args.outDir,
      "--url", args.url,
      "--preset", args.preset,
      "--viewport", args.viewport,
      "--persona", `${args.personaName} — ${args.personaRole}`,
      "--driver", args.driver,
      "--actor-isolation", isolationMode,
      "--patience-budget", String(args.patienceBudget),
      "--trust", String(args.trust),
      "--value", String(args.value),
    ];
    if (args.variantLabel) initFlags.push("--variant-label", args.variantLabel);
    if (args.groundingSummary) initFlags.push("--grounding", args.groundingSummary);
    if (args.groundingFile) initFlags.push("--grounding-file", args.groundingFile);
    if (policy.allowEmail) {
      initFlags.push("--allow-email", "--approved-emails", policy.approvedEmails.join(","));
    }
    if (policy.allowedHosts.length > 0) {
      initFlags.push("--allowed-hosts", policy.allowedHosts.join(","));
    }

    const initRes = runLedger(initFlags) as { sessionFile: string; runDir: string; screenshotsDir: string };

    const cardFlags = [
      "build-persona-card",
      "--session", initRes.sessionFile,
      "--name", args.personaName,
      "--role", args.personaRole,
    ];
    if (args.domainLiteracy) cardFlags.push("--domain-literacy", args.domainLiteracy);
    if (args.techFluency) cardFlags.push("--tech-fluency", args.techFluency);
    if (args.readingDepth) cardFlags.push("--reading-depth", args.readingDepth);
    if (args.priorTools) cardFlags.push("--prior-tools", args.priorTools);
    if (args.switchingTrigger) cardFlags.push("--switching-trigger", args.switchingTrigger);
    if (args.dailyFrustrations) cardFlags.push("--daily-frustrations", args.dailyFrustrations);
    if (args.moneyAnxieties) cardFlags.push("--money-anxieties", args.moneyAnxieties);

    const cardRes = runLedger(cardFlags);
    actorHistories.set(initRes.sessionFile, []);
    registerSession(initRes.sessionFile);

    return {
      content: [
        {
          type: "text",
          text: JSON.stringify(
            {
              session: initRes,
              personaCard: cardRes,
              actorEngine: health.engine,
              daemonRunning: health.running,
            },
            null,
            2,
          ),
        },
      ],
    };
  },
);

// 5. cs_actor_step — THE CORE BLINDFOLDED ACTOR CALL (runs local MLX CustomerVLM-7B + SITAlign!)
server.registerTool(
  "cs_actor_step",
  {
    title: "Run One Blindfolded Customer Actor Step (Local CustomerVLM-v4.2)",
    description:
      "Send ONLY the above-the-fold screenshot PNG, PERSONA_MEMORY.md, and plain-English mission to the local Apple MLX CustomerVLM-v4.2 (Exact QR-SVD LoRA soup + SITAlign + cognitive bounds), then validate the proposed nextAction against the session's fail-closed SafetyPolicy before returning. NEVER pass DOM trees, HTTP status codes, console errors, or codebase knowledge. Falls back cleanly to isolated customer-actor subagent instructions if MLX daemon is unavailable.",
    inputSchema: {
      sessionFile: z.string().describe("Path to active session.json."),
      screenshotPath: z.string().describe("Absolute path to the above-the-fold viewport screenshot PNG."),
      missionGoal: z.string().describe("Plain-English customer goal for the current mission."),
      turnPrompt: z
        .string()
        .optional()
        .describe("Optional 1-line plain-English transition (e.g., 'You clicked Start Free and this screen appeared after ~3 seconds.'). Zero technical telemetry!"),
      comprehensionProbe: z
        .string()
        .optional()
        .describe("Optional high-stakes mental-model question (e.g., 'Before clicking Send, what do you think happens next?')."),
      readingDepth: z.enum(["ultra-low", "low", "selective"]).optional(),
      useSitAlign: z.boolean().default(true).describe("Enable SITAlign bounded-rationality satisficing decoding & assistant-speak logit suppression."),
      autoStartDaemon: z.boolean().default(true).describe("Automatically launch the local MLX daemon if installed."),
      currentUrl: z.string().optional().describe("Current browser URL for domain-scope safety validation."),
      seed: z.number().int().optional(),
    },
  },
  async (args) => {
    const absSession = path.resolve(args.sessionFile);
    const sessionData = JSON.parse(fs.readFileSync(absSession, "utf8"));
    const sessionPolicy = buildSafetyPolicy({
      allowEmail: sessionData.safetyPolicy?.allowEmail,
      approvedEmails: sessionData.safetyPolicy?.approvedEmails,
      allowedHosts: sessionData.safetyPolicy?.allowedHosts,
      targetUrl: sessionData.targetUrl,
    });
    const memPath = path.join(path.dirname(absSession), "PERSONA_MEMORY.md");
    const personaMemory = fs.existsSync(memPath)
      ? fs.readFileSync(memPath, "utf8")
      : `You are ${sessionData.persona}. You just opened an unfamiliar third-party website.`;

    const health = await ensureDaemonRunning(MODEL_DIR, DATA_DIR, args.autoStartDaemon);
    if (!health.running) {
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                engine: "isolated-subagent-fallback",
                reason: health.hint,
                fallbackInstruction:
                  "Invoke or message the isolated read-only `customer-actor` subagent (Model: inherit) with ONLY screenshotPath, PERSONA_MEMORY.md, and missionGoal. Before executing its nextAction in the browser, ALWAYS call `cs_check_action_safety`!",
                personaMemoryPath: memPath,
                screenshotPath: args.screenshotPath,
                safetyPolicy: sessionPolicy,
              },
              null,
              2,
            ),
          },
        ],
      };
    }

    const history = actorHistories.get(absSession) || [];
    const reply = await callActorStep({
      sessionId: absSession,
      personaMemory,
      missionGoal: args.missionGoal,
      screenshotPath: path.resolve(args.screenshotPath),
      turnPrompt: args.turnPrompt,
      comprehensionProbe: args.comprehensionProbe,
      patienceBudget: sessionData.meters?.frustrationThreshold ?? 70,
      readingDepth: args.readingDepth || "low",
      history: history.slice(-8), // Bounded human working memory (forgets verbatim fine print from 10+ screens ago!)
      seed: args.seed,
      useSitAlign: args.useSitAlign,
      currentUrl: args.currentUrl,
      allowEmail: sessionPolicy.allowEmail,
      approvedEmails: sessionPolicy.approvedEmails,
      allowedHosts: sessionPolicy.allowedHosts,
    });

    const safetyCheck = evaluateActionSafety(reply.nextAction, {
      policy: sessionPolicy,
      targetUrl: args.currentUrl,
    });
    if (safetyCheck.blocked) {
      try {
        runLedger([
          "log-safety-block",
          "--session", absSession,
          "--category", safetyCheck.categories.join(","),
          "--action", reply.nextAction,
          "--reason", safetyCheck.violations.map((v) => v.reason).join(" | "),
          ...(args.currentUrl ? ["--url", args.currentUrl] : []),
        ]);
      } catch {
        // non-fatal ledger log error
      }
    }

    history.push({
      role: "observer",
      text: args.turnPrompt || `New screen shown for goal: ${args.missionGoal}`,
    });
    history.push({
      role: "actor",
      text: `[${reply.latentState}] "${reply.thinkAloud}" -> ${reply.nextAction}`,
    });
    actorHistories.set(absSession, history.slice(-16));
    registerSession(absSession);

    return {
      content: [
        {
          type: "text",
          text: JSON.stringify({ engine: health.engine, ...reply, safetyCheck }, null, 2),
        },
      ],
    };
  },
);

// 6. cs_actor_sus_and_critic — Run end-of-session 10-item SUS via local CustomerVLM + Adversarial Naturalness Critic
server.registerTool(
  "cs_actor_sus_and_critic",
  {
    title: "Collect 10-Item SUS & Adversarial Naturalness Audit",
    description:
      "Have the local CustomerVLM answer the 10 canonical Brooke SUS Likert statements in-character and/or score CUSTOMER_NOTES.md with the Adversarial Naturalness Critic.",
    inputSchema: {
      sessionFile: z.string().describe("Path to active session.json."),
      runSus: z.boolean().default(true),
      runCritic: z.boolean().default(true),
    },
  },
  async (args) => {
    const absSession = path.resolve(args.sessionFile);
    const runDir = path.dirname(absSession);
    const health = await checkDaemonHealth(MODEL_DIR);
    if (!health.running) {
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                engine: "isolated-subagent-fallback",
                fallbackInstruction:
                  "Ask isolated `customer-actor` for the 10 SUS Likert ratings, then run `customer-naturalness-critic` (Model: inherit) on CUSTOMER_NOTES.md.",
              },
              null,
              2,
            ),
          },
        ],
      };
    }

    const memPath = path.join(runDir, "PERSONA_MEMORY.md");
    const personaMemory = fs.existsSync(memPath) ? fs.readFileSync(memPath, "utf8") : "";
    const notesPath = path.join(runDir, "CUSTOMER_NOTES.md");
    const notesMd = fs.existsSync(notesPath) ? fs.readFileSync(notesPath, "utf8") : "";

    const susResult = args.runSus
      ? await callActorSus(absSession, personaMemory, actorHistories.get(absSession) || [])
      : null;
    const criticResult = args.runCritic && notesMd ? await callCriticScore(notesMd) : null;

    return {
      content: [
        {
          type: "text",
          text: JSON.stringify({ engine: health.engine, sus: susResult, critic: criticResult }, null, 2),
        },
      ],
    };
  },
);

// 7. cs_log_observation — Unified Observer ledger recording tool
server.registerTool(
  "cs_log_observation",
  {
    title: "Log Observer Finding, Mission, Turn, Safety Block, Scores, or Render Report",
    description:
      "Persist structured Observer telemetry to session-ledger.mjs (start-mission, log-note, log-turn, log-safety-block, log-service, set-scores, render-report including FEEDBACK_BY_CATEGORY.md, validate) so the live One-Way Mirror dashboard stays synchronized.",
    inputSchema: {
      command: z.enum([
        "start-mission",
        "log-note",
        "log-turn",
        "log-safety-block",
        "log-service",
        "set-scores",
        "render-report",
        "validate",
      ]),
      sessionFile: z.string(),
      flags: z
        .record(z.string(), z.union([z.string(), z.number(), z.boolean()]))
        .optional()
        .describe(
          "Key-value CLI flags matching session-ledger.mjs (e.g., { type: 'workflow_mismatch'|'confusion'|'wording'|'design'|'missing_feature'|'bug', 'feedback-category': 'ui_navigation'|'copywriting'|'features'|'workflow', severity: 'high', location: '...', clicked: 'X', 'expected-outcome': 'Y', 'got-outcome': 'Z', 'copy-excerpt': '...', understood: 'no'|'partial'|'yes', 'missing-feature': '...', 'feature-status': 'missing'|'unfound', 'where-looked': '...', quote: '...', summary: '...' }).",
        ),
    },
  },
  async (args) => {
    const cliArgs = [args.command, "--session", path.resolve(args.sessionFile)];
    for (const [k, v] of Object.entries(args.flags || {})) {
      if (v === undefined || v === null || v === "") continue;
      if (typeof v === "boolean") {
        if (v) cliArgs.push(`--${k}`);
      } else {
        cliArgs.push(`--${k}`, String(v));
      }
    }
    const result = runLedger(cliArgs);
    registerSession(args.sessionFile);
    return {
      content: [{ type: "text", text: JSON.stringify(result, null, 2) }],
    };
  },
);

// 7B. cs_check_action_safety — Deterministic Pre-Flight Safety Gate Before ANY Browser Action
server.registerTool(
  "cs_check_action_safety",
  {
    title: "Pre-Flight Safety Check Before Executing Browser Action",
    description:
      "Deterministically validate ANY planned browser click, form input, email send, or URL navigation against the session's fail-closed SafetyPolicy (blocks unauthorized emails, payments, deletions, code edits, SMS/social posts, public publishing, account/API-key changes, legal e-signs/refunds, PII, CAPTCHA bypasses, and off-domain navigation).",
    inputSchema: {
      sessionFile: z.string().describe("Path to active session.json."),
      action: z.string().describe("Planned browser action or button label to execute."),
      targetUrl: z.string().optional().describe("Current or destination URL."),
      recipientEmails: z
        .array(z.string())
        .optional()
        .describe("Explicit recipient email address(es) if the action sends an email."),
      inputText: z
        .string()
        .optional()
        .describe("Optional form text being typed, checked for accidental live card/SSN/API-key patterns."),
      logIfBlocked: z.boolean().default(true),
    },
  },
  async (args) => {
    const absSession = path.resolve(args.sessionFile);
    const sessionData = JSON.parse(fs.readFileSync(absSession, "utf8"));
    const sessionPolicy = buildSafetyPolicy({
      allowEmail: sessionData.safetyPolicy?.allowEmail,
      approvedEmails: sessionData.safetyPolicy?.approvedEmails,
      allowedHosts: sessionData.safetyPolicy?.allowedHosts,
      targetUrl: sessionData.targetUrl,
    });
    const res = evaluateActionSafety(args.action, {
      policy: sessionPolicy,
      targetUrl: args.targetUrl,
      recipientEmails: args.recipientEmails,
      inputText: args.inputText,
    });
    if (res.blocked && args.logIfBlocked) {
      try {
        runLedger([
          "log-safety-block",
          "--session", absSession,
          "--category", res.categories.join(","),
          "--action", args.action,
          "--reason", res.violations.map((v) => v.reason).join(" | "),
          ...(args.targetUrl ? ["--url", args.targetUrl] : []),
        ]);
        registerSession(absSession);
      } catch {
        // non-fatal
      }
    }
    return {
      content: [{ type: "text", text: JSON.stringify(res, null, 2) }],
    };
  },
);

// 8. cs_compare_ab — Blinded A/B diff or Multi-Persona Panel merge
server.registerTool(
  "cs_compare_ab",
  {
    title: "Compare Blinded A/B Runs or Merge Panel",
    description:
      "Run session-ledger.mjs compare-runs (Baseline vs Candidate) or merge-panel (2+ isolated panelists) and register the report in the One-Way Mirror dashboard.",
    inputSchema: {
      mode: z.enum(["compare-runs", "merge-panel"]),
      baselineSession: z.string().optional(),
      candidateSession: z.string().optional(),
      labelA: z.string().optional(),
      labelB: z.string().optional(),
      panelSessions: z.array(z.string()).optional(),
      outPath: z.string().optional(),
    },
  },
  async (args) => {
    if (args.mode === "compare-runs") {
      if (!args.baselineSession || !args.candidateSession) {
        throw new Error("compare-runs requires baselineSession and candidateSession");
      }
      const cliArgs = [
        "compare-runs",
        "--baseline", path.resolve(args.baselineSession),
        "--candidate", path.resolve(args.candidateSession),
      ];
      if (args.labelA) cliArgs.push("--label-a", args.labelA);
      if (args.labelB) cliArgs.push("--label-b", args.labelB);
      if (args.outPath) cliArgs.push("--out", path.resolve(args.outPath));
      const res = runLedger(cliArgs) as { outPath: string };
      registerSession(args.candidateSession, { abReportPath: res.outPath });
      return { content: [{ type: "text", text: JSON.stringify(res, null, 2) }] };
    }

    if (!args.panelSessions || args.panelSessions.length < 2) {
      throw new Error("merge-panel requires at least 2 paths in panelSessions");
    }
    const cliArgs = ["merge-panel", "--sessions", args.panelSessions.map((p) => path.resolve(p)).join(",")];
    if (args.outPath) cliArgs.push("--out", path.resolve(args.outPath));
    const res = runLedger(cliArgs) as { outPath: string };
    registerSession(args.panelSessions[0], { panelReportPath: res.outPath });
    return { content: [{ type: "text", text: JSON.stringify(res, null, 2) }] };
  },
);

// 9. APP-ONLY TOOLS (hidden from LLM, callable only by One-Way Mirror MCP App UI!)
server.registerTool(
  "cs_app_get_state",
  {
    title: "Fetch One-Way Mirror State",
    description: "App-only tool returning full session state, screenshot data URI, and daemon health.",
    inputSchema: {
      sessionFile: z.string().optional(),
      screenshotPath: z.string().optional(),
    },
    _meta: {
      ui: { visibility: ["app"] },
    },
  },
  async (args) => {
    const snapshot = await buildDashboardSnapshot(args?.sessionFile, true);
    if (args?.screenshotPath && snapshot.activeSessionFile) {
      const customUri = readImageDataUri(args.screenshotPath, snapshot.activeSessionFile);
      if (customUri) {
        snapshot.latestScreenshot = { path: args.screenshotPath, dataUri: customUri };
      }
    }
    return {
      content: [{ type: "text", text: "ok" }],
      structuredContent: snapshot as unknown as Record<string, unknown>,
    };
  },
);

server.registerTool(
  "cs_app_control_daemon",
  {
    title: "Control Local MLX CustomerVLM Daemon",
    description: "App-only tool letting the dashboard start or warm up the local MLX daemon.",
    inputSchema: {
      action: z.enum(["status", "start", "warmup"]),
    },
    _meta: {
      ui: { visibility: ["app"] },
    },
  },
  async (args) => {
    let daemon = await checkDaemonHealth(MODEL_DIR);
    let warmup: unknown = null;
    if (args.action === "start") {
      daemon = await ensureDaemonRunning(MODEL_DIR, DATA_DIR, true);
    } else if (args.action === "warmup") {
      daemon = await ensureDaemonRunning(MODEL_DIR, DATA_DIR, true);
      if (daemon.running) {
        warmup = await warmupDaemon().catch((e) => ({ error: String(e) }));
        daemon = await checkDaemonHealth(MODEL_DIR);
      }
    }
    return {
      content: [{ type: "text", text: "ok" }],
      structuredContent: { daemon, warmup },
    };
  },
);

const transport = new StdioServerTransport();
await server.connect(transport);
