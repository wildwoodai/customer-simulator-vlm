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
import {
  bootIosSimulator,
  captureIosScreenshot,
  checkXcodeAvailable,
  collectIosCrashesSince,
  configureIosSimulatorUi,
  executeSafeIosTouchAction,
  getActiveIosBridge,
  listInstalledIosApps,
  listIosSimulators,
  openIosUrl,
  startOrReuseIosBridge,
  stopAllIosBridges,
  stopIosBridge,
} from "./ios-driver.js";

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
  version: "4.4.0",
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
      url: z
        .string()
        .optional()
        .describe("Target web app URL (optional when iosBundleId is provided; defaults to ios://<bundleId>)."),
      preset: z
        .enum([
          "feedback-audit",
          "ios-app",
          "kids-ipad",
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
      personaName: z.string().describe("Customer persona name (e.g., Maya Chen or Mateo, age 7)."),
      personaRole: z.string().describe("Customer day job & archetype (e.g., Busy Solo Studio Owner - Skimmer, or 7-Year-Old 2nd Grader on iPad)."),
      driver: z.enum(["chrome-devtools", "browser-subagent", "ios-simulator"]).default("browser-subagent"),
      touchProfile: z
        .enum(["adult", "child"])
        .optional()
        .describe("Touch ergonomics & audit profile ('child' enforces 60pt target floor, kid motor jitter, and grade-1/2 copy audit; auto-set for preset='kids-ipad')."),
      childAge: z
        .number()
        .int()
        .min(4)
        .max(12)
        .optional()
        .describe("Child age (4-12, default 7 when touchProfile='child' or preset='kids-ipad')."),
      iosUdid: z
        .string()
        .optional()
        .describe("Explicit Xcode iOS/iPadOS Simulator UDID (from cs_ios_devices) when driver='ios-simulator'."),
      iosBundleId: z
        .string()
        .optional()
        .describe("Target iOS app bundle identifier (e.g., com.company.app or com.apple.mobilesafari)."),
      iosDeviceName: z.string().optional().describe("Human-readable Simulator device name (e.g., iPhone 18 Pro)."),
      allowedBundleIds: z
        .array(z.string())
        .default([])
        .describe("Additional allowed iOS bundle IDs for Simulator touch runs (iosBundleId is automatically included)."),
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
    const resolvedUrl =
      (args.url || "").trim() || (args.iosBundleId ? `ios://${args.iosBundleId.trim()}` : "");
    if (!resolvedUrl) {
      throw new Error("cs_init_session requires either `url` or `iosBundleId`.");
    }
    const resolvedTouchProfile = args.touchProfile || (args.preset === "kids-ipad" ? "child" : "adult");
    const resolvedChildAge = args.childAge ?? (resolvedTouchProfile === "child" ? 7 : undefined);
    const resolvedViewport =
      args.viewport === "1440x900" && args.preset === "kids-ipad" ? "820x1180" : args.viewport;
    const resolvedDriver =
      args.driver === "browser-subagent" &&
      (args.iosUdid || args.iosBundleId || args.preset === "ios-app" || args.preset === "kids-ipad")
        ? "ios-simulator"
        : args.driver;

    const policy = buildSafetyPolicy({
      allowEmail: args.allowEmail,
      approvedEmails: args.approvedEmails,
      allowedHosts: args.allowedHosts,
      allowedBundleIds: args.allowedBundleIds,
      targetUrl: resolvedUrl,
      targetBundleId: args.iosBundleId,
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
      "--url", resolvedUrl,
      "--preset", args.preset,
      "--viewport", resolvedViewport,
      "--persona", `${args.personaName} — ${args.personaRole}`,
      "--driver", resolvedDriver,
      "--touch-profile", resolvedTouchProfile,
      "--actor-isolation", resolvedTouchProfile === "child" ? "isolated-subagent" : isolationMode,
      "--patience-budget", String(args.patienceBudget),
      "--trust", String(args.trust),
      "--value", String(args.value),
    ];
    if (resolvedChildAge !== undefined) initFlags.push("--child-age", String(resolvedChildAge));
    if (args.iosUdid) initFlags.push("--ios-udid", args.iosUdid);
    if (args.iosBundleId) initFlags.push("--ios-bundle-id", args.iosBundleId);
    if (args.iosDeviceName) initFlags.push("--ios-device-name", args.iosDeviceName);
    if (args.variantLabel) initFlags.push("--variant-label", args.variantLabel);
    if (args.groundingSummary) initFlags.push("--grounding", args.groundingSummary);
    if (args.groundingFile) initFlags.push("--grounding-file", args.groundingFile);
    if (policy.allowEmail) {
      initFlags.push("--allow-email", "--approved-emails", policy.approvedEmails.join(","));
    }
    if (policy.allowedHosts.length > 0) {
      initFlags.push("--allowed-hosts", policy.allowedHosts.join(","));
    }
    if (policy.allowedBundleIds.length > 0) {
      initFlags.push("--allowed-bundle-ids", policy.allowedBundleIds.join(","));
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
      allowedBundleIds: sessionData.safetyPolicy?.allowedBundleIds,
      targetUrl: sessionData.targetUrl,
      targetBundleId: sessionData.iosTarget?.bundleId,
    });
    const memPath = path.join(path.dirname(absSession), "PERSONA_MEMORY.md");
    const personaMemory = fs.existsSync(memPath)
      ? fs.readFileSync(memPath, "utf8")
      : `You are ${sessionData.persona}. You just opened an unfamiliar third-party app.`;

    const isKidsSession = sessionData.touchProfile === "child" || sessionData.preset === "kids-ipad";
    const health = await ensureDaemonRunning(MODEL_DIR, DATA_DIR, args.autoStartDaemon);

    // Kids-mode routing: if local MLX has our dedicated swap-in CustomerVLM-Kids LoRA installed,
    // run it locally with actorProfile='child'! Otherwise fall back cleanly to the isolated
    // `customer-actor` subagent (never routing a 7-year-old through adult-only LoRA weights!).
    if (isKidsSession && (!health.running || !health.kidsAdapterAvailable)) {
      const age = sessionData.childAge ?? 7;
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                engine: "isolated-subagent-kids-mode",
                reason: `Session is in Kids Mode (age ${age}, touchProfile='child') and local CustomerVLM-Kids LoRA is not active. Routing to the physically isolated read-only 'customer-actor' subagent preserves authentic age-${age} voice, reading ceiling, and grade-level mistakes.`,
                fallbackInstruction:
                  `Invoke or message the isolated read-only \`customer-actor\` subagent (Model: inherit) with ONLY screenshotPath, PERSONA_MEMORY.md, and plain-English kid missionGoal. Execute gestures via \`cs_ios_action\` (which applies 60pt child target checks, motor jitter, and Layer-1+Layer-2 safety guardrails automatically).`,
                personaMemoryPath: memPath,
                screenshotPath: args.screenshotPath,
                childAge: age,
                touchProfile: "child",
                safetyPolicy: sessionPolicy,
              },
              null,
              2,
            ),
          },
        ],
      };
    }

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
      actorProfile: isKidsSession ? "child" : "adult",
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

// 7B. cs_check_action_safety — Deterministic Pre-Flight Safety Gate Before ANY Browser or iOS Touch Action
server.registerTool(
  "cs_check_action_safety",
  {
    title: "Pre-Flight Safety Check Before Executing Browser or iOS Touch Action",
    description:
      "Deterministically validate ANY planned browser click, iOS touch gesture, form input, email send, URL navigation, or bundle launch against the session's fail-closed SafetyPolicy (blocks unauthorized emails, payments/StoreKit/Apple Pay, deletions, code edits, SMS/iMessage/social posts, public publishing, account/API-key changes, legal e-signs/refunds, PII, CAPTCHA bypasses, off-domain URLs, and out-of-scope iOS bundles).",
    inputSchema: {
      sessionFile: z.string().describe("Path to active session.json."),
      action: z.string().describe("Planned browser click or iOS touch gesture / button label to execute."),
      targetUrl: z.string().optional().describe("Current or destination URL."),
      targetBundleId: z.string().optional().describe("Target iOS bundle identifier."),
      elementLabels: z
        .array(z.string())
        .optional()
        .describe("Optional accessibility labels inspected under the target tap point."),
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
      allowedBundleIds: sessionData.safetyPolicy?.allowedBundleIds,
      targetUrl: sessionData.targetUrl,
      targetBundleId: sessionData.iosTarget?.bundleId,
    });
    const res = evaluateActionSafety(args.action, {
      policy: sessionPolicy,
      targetUrl: args.targetUrl,
      targetBundleId: args.targetBundleId,
      elementLabels: args.elementLabels,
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

// 7C. cs_ios_devices — Discover & Boot Xcode iOS/iPadOS Simulators (Explicit UDID)
server.registerTool(
  "cs_ios_devices",
  {
    title: "List or Boot Xcode iOS/iPadOS Simulators",
    description:
      "List available Xcode iOS & iPadOS Simulators with explicit UDIDs, check Xcode tooling, inspect installed user apps (+ Mobile Safari) on a specific UDID, or boot an explicit Simulator UDID.",
    inputSchema: {
      udid: z
        .string()
        .optional()
        .describe("Optional explicit Simulator UDID to inspect installed apps or boot."),
      listApps: z
        .boolean()
        .default(false)
        .describe("If true and udid is provided, list installed user apps + com.apple.mobilesafari on that Simulator."),
      boot: z
        .boolean()
        .default(false)
        .describe("If true and udid is provided, boot that explicit Simulator UDID and wait until ready."),
      openSimulatorApp: z
        .boolean()
        .default(false)
        .describe("If true along with boot=true, bring Simulator.app GUI forward for the user to watch."),
    },
  },
  async (args) => {
    const xcode = checkXcodeAvailable();
    if (!xcode.available) {
      return { content: [{ type: "text", text: JSON.stringify({ xcode, devices: [] }, null, 2) }] };
    }
    let bootResult: Record<string, unknown> | null = null;
    if (args.boot && args.udid) {
      bootResult = await bootIosSimulator(args.udid, args.openSimulatorApp);
    }
    const devices = await listIosSimulators();
    const installedApps = args.udid && args.listApps ? await listInstalledIosApps(args.udid, true) : undefined;
    return {
      content: [
        {
          type: "text",
          text: JSON.stringify(
            {
              xcode,
              bootResult,
              bootedCount: devices.filter((d) => d.state === "Booted").length,
              devices,
              installedApps,
            },
            null,
            2,
          ),
        },
      ],
    };
  },
);

// 7D. cs_ios_session_start — Start Zero-Target-Code-Mod XCUITest Touch Bridge on Explicit Simulator UDID
server.registerTool(
  "cs_ios_session_start",
  {
    title: "Start Xcode iOS Simulator Touch Bridge",
    description:
      "Boot an explicit Xcode iOS/iPadOS Simulator UDID, optionally apply appearance/Dynamic Type/status bar settings, launch our standalone zero-target-code-modification XCUITest Touch Bridge (supports real tap, double-tap, long-press, swipe/drag, pinch, two-finger rotate, iOS keyboard typing, and Observer-only 44pt/occlusion telemetry), and optionally launch/activate the target app or open a URL in Mobile Safari.",
    inputSchema: {
      udid: z.string().describe("Explicit Xcode Simulator UDID (from cs_ios_devices — never 'booted')."),
      bundleId: z
        .string()
        .default("com.apple.mobilesafari")
        .describe("Target iOS app bundle identifier (e.g., com.company.app or com.apple.mobilesafari)."),
      openUrl: z
        .string()
        .optional()
        .describe("Optional URL or Universal Link to open on the Simulator after starting."),
      launchMode: z
        .enum(["attach", "activate", "launch"])
        .default("activate")
        .describe("'attach' keeps existing state untouched, 'activate' brings already-running app foreground without resetting login, 'launch' fresh-launches the app."),
      appearance: z.enum(["light", "dark"]).optional(),
      contentSize: z
        .string()
        .optional()
        .describe("Optional Dynamic Type category (e.g., 'L' standard or 'accessibility-extra-extra-extra-large' for AX5)."),
      cleanStatusBar: z.boolean().default(false),
      openSimulatorApp: z.boolean().default(false),
      initialScreenshotPath: z
        .string()
        .optional()
        .describe("Optional absolute PNG path to capture the initial above-the-fold Simulator screenshot."),
      sessionFile: z
        .string()
        .optional()
        .describe("Optional session.json path to refresh One-Way Mirror registration."),
    },
  },
  async (args) => {
    await bootIosSimulator(args.udid, args.openSimulatorApp);
    const uiApplied = await configureIosSimulatorUi(args.udid, {
      appearance: args.appearance,
      contentSize: args.contentSize,
      cleanStatusBar: args.cleanStatusBar,
    });

    if (args.openUrl) {
      await openIosUrl(args.udid, args.openUrl);
    }

    const { bridge, reused, startupInfo } = await startOrReuseIosBridge({
      udid: args.udid,
      bundleId: args.bundleId,
      pluginRoot: PLUGIN_ROOT,
      dataDir: DATA_DIR,
    });

    let appAction: Record<string, unknown> | null = null;
    if (args.launchMode === "launch") {
      appAction = await bridge.sendCommand("launch_app", { bundleId: args.bundleId }, 20000);
    } else if (args.launchMode === "activate") {
      appAction = await bridge.sendCommand("activate_app", { bundleId: args.bundleId }, 15000);
    }

    let initialScreenshot: Record<string, unknown> | null = null;
    if (args.initialScreenshotPath) {
      await new Promise((r) => setTimeout(r, 450));
      initialScreenshot = await captureIosScreenshot(args.udid, args.initialScreenshotPath);
    }
    if (args.sessionFile) registerSession(args.sessionFile);

    return {
      content: [
        {
          type: "text",
          text: JSON.stringify(
            {
              status: "ios_touch_bridge_ready",
              reused,
              udid: args.udid,
              bundleId: args.bundleId,
              uiApplied,
              startupInfo,
              appAction,
              initialScreenshot,
            },
            null,
            2,
          ),
        },
      ],
    };
  },
);

// 7E. cs_ios_action — Fail-Closed Real Touch Gesture, Screenshot & Observer-Only AX Telemetry Tool
server.registerTool(
  "cs_ios_action",
  {
    title: "Execute Safe Touch Gesture or Capture Screenshot on Xcode iOS Simulator",
    description:
      "Execute one real iOS/iPadOS touch gesture (tap, double_tap, long_press, swipe, pinch, rotate_gesture, type_text, press_key, set_orientation), capture a native retina screenshot, inspect Observer-only accessibility/44pt/keyboard-occlusion telemetry (NEVER send snapshot_ax to the blindfolded Actor!), scan for Jetsam/crash .ips reports, or stop the bridge. Runs Layer-1 (intent/bundle/URL) + Layer-2 (pre-tap element inspection) fail-closed safety checks BEFORE touching the screen.",
    inputSchema: {
      udid: z.string().describe("Explicit Xcode Simulator UDID."),
      action: z.enum([
        "screenshot",
        "tap",
        "double_tap",
        "long_press",
        "rapid_tap",
        "swipe",
        "pinch",
        "rotate_gesture",
        "type_text",
        "press_key",
        "set_orientation",
        "open_url",
        "launch_app",
        "activate_app",
        "terminate_app",
        "snapshot_ax",
        "collect_crashes",
        "stop_bridge",
      ]),
      sessionFile: z
        .string()
        .optional()
        .describe("Active session.json path (loads safetyPolicy, auto-logs SAFETY-NNN blocks, refreshes One-Way Mirror)."),
      bundleId: z.string().optional().describe("Override target iOS bundle ID for this action."),
      actorIntent: z
        .string()
        .optional()
        .describe("Plain-English Actor action being executed (checked by Layer-1 & Layer-2 safety guards)."),
      x: z.number().optional().describe("Tap X coordinate (normalized 0..1 by default when <=1, or iOS points)."),
      y: z.number().optional().describe("Tap Y coordinate (normalized 0..1 by default when <=1, or iOS points)."),
      normalized: z.boolean().optional().describe("Explicitly treat coordinates as 0..1 normalized screen ratios."),
      label: z.string().optional().describe("Visible button/element label to tap or type into."),
      identifier: z.string().optional().describe("Accessibility identifier (Observer fallback)."),
      index: z.number().int().min(0).optional(),
      direction: z
        .enum(["up", "down", "left", "right", "edge-back", "pull-to-refresh"])
        .optional()
        .describe("Swipe shortcut direction (note: 'up' scrolls page content downward)."),
      fromX: z.number().optional(),
      fromY: z.number().optional(),
      toX: z.number().optional(),
      toY: z.number().optional(),
      duration: z.number().optional().describe("Press/long-press duration in seconds."),
      count: z.number().int().min(2).max(6).optional().describe("Tap count for action='rapid_tap' (impatient child rage-tap, default 3)."),
      intervalMs: z.number().min(30).max(400).optional().describe("Delay between taps in ms for action='rapid_tap' (default 90)."),
      holdDuration: z.number().optional().describe("Initial hold before drag in seconds (use 0.35 for drag-and-drop)."),
      dropEarlyRatio: z
        .number()
        .min(0.25)
        .max(1.0)
        .optional()
        .describe("Simulates child finger lifting early during drag-and-drop (e.g., 0.72 drops at 72% of drag path)."),
      touchProfile: z
        .enum(["adult", "child"])
        .optional()
        .describe("Override touch profile ('child' enforces 60pt target floor, kid motor jitter, and grade-1/2 copy audit on snapshot_ax)."),
      childAge: z.number().int().min(4).max(12).optional().describe("Child age for readability & motor sigma calibration (default 7)."),
      childMotorNoise: z
        .boolean()
        .optional()
        .describe("Apply realistic Gaussian kid finger tap jitter (~10pt sigma). Defaults to true when session touchProfile='child'."),
      childMotorSigmaPt: z.number().min(0).max(20).optional().describe("Custom Gaussian tap jitter sigma in points."),
      seed: z.number().int().optional().describe("Optional deterministic PRNG seed for childMotorNoise."),
      scale: z.number().optional().describe("Pinch scale (>1 zoom in, <1 zoom out)."),
      velocity: z.number().optional().describe("Pinch or rotate velocity."),
      rotation: z.number().optional().describe("Two-finger rotation in radians."),
      text: z.string().optional().describe("Text to type via the iOS software keyboard."),
      clearFirst: z.boolean().optional(),
      submit: z.boolean().optional(),
      key: z.enum(["return", "delete", "escape", "tab", "space", "home"]).optional(),
      orientation: z.enum(["portrait", "landscapeLeft", "landscapeRight", "portraitUpsideDown"]).optional(),
      url: z.string().optional().describe("Destination URL for open_url."),
      recipientEmails: z.array(z.string()).optional(),
      screenshotPath: z
        .string()
        .optional()
        .describe("PNG path for action='screenshot', OR optional post-action screenshot capture after any gesture!"),
      settleMs: z.number().int().min(0).max(5000).default(450),
    },
  },
  async (args) => {
    const absSession = args.sessionFile ? path.resolve(args.sessionFile) : null;
    let sessionData: any = null;
    if (absSession && fs.existsSync(absSession)) {
      sessionData = JSON.parse(fs.readFileSync(absSession, "utf8"));
    }

    const policy = buildSafetyPolicy({
      allowEmail: sessionData?.safetyPolicy?.allowEmail,
      approvedEmails: sessionData?.safetyPolicy?.approvedEmails,
      allowedHosts: sessionData?.safetyPolicy?.allowedHosts,
      allowedBundleIds: sessionData?.safetyPolicy?.allowedBundleIds,
      targetUrl: sessionData?.targetUrl,
      targetBundleId: sessionData?.iosTarget?.bundleId,
    });

    const logSafetyBlock = (categories: string[], reason: string, actionLabel: string) => {
      if (!absSession) return;
      try {
        runLedger([
          "log-safety-block",
          "--session", absSession,
          "--category", categories.join(","),
          "--action", actionLabel,
          "--reason", reason,
          ...(args.url ? ["--url", args.url] : []),
        ]);
        registerSession(absSession);
      } catch {
        // non-fatal
      }
    };

    if (args.action === "stop_bridge") {
      const stopped = await stopIosBridge(args.udid);
      return { content: [{ type: "text", text: JSON.stringify({ status: "stopped", udid: args.udid, stopped }, null, 2) }] };
    }

    if (args.action === "screenshot") {
      const outPath =
        args.screenshotPath ||
        (absSession
          ? path.join(path.dirname(absSession), "screenshots", `ios-${Date.now()}.png`)
          : path.join(DATA_DIR, `ios-${Date.now()}.png`));
      const shot = await captureIosScreenshot(args.udid, outPath);
      if (absSession) registerSession(absSession);
      return { content: [{ type: "text", text: JSON.stringify({ status: "captured", screenshot: shot }, null, 2) }] };
    }

    if (args.action === "collect_crashes") {
      const bridge = getActiveIosBridge(args.udid);
      const sinceMs = bridge ? bridge.startedAtMs : Date.now() - 3600_000;
      const crashes = collectIosCrashesSince(sinceMs);
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({ status: "ok", crashCount: crashes.length, crashes }, null, 2),
          },
        ],
      };
    }

    if (args.action === "open_url") {
      if (!args.url) throw new Error("cs_ios_action(action='open_url') requires `url`.");
      const urlCheck = evaluateActionSafety(args.actorIntent || `Open URL ${args.url}`, {
        policy,
        targetUrl: args.url,
        recipientEmails: args.recipientEmails,
      });
      if (urlCheck.blocked) {
        logSafetyBlock(
          urlCheck.categories,
          urlCheck.violations.map((v) => v.reason).join(" | "),
          args.actorIntent || `open_url ${args.url}`,
        );
        return { content: [{ type: "text", text: JSON.stringify({ blocked: true, safetyCheck: urlCheck }, null, 2) }] };
      }
      await openIosUrl(args.udid, args.url);
      let shot: Record<string, unknown> | null = null;
      if (args.screenshotPath) {
        await new Promise((r) => setTimeout(r, args.settleMs));
        shot = await captureIosScreenshot(args.udid, args.screenshotPath);
      }
      if (absSession) registerSession(absSession);
      return {
        content: [
          { type: "text", text: JSON.stringify({ blocked: false, status: "opened_url", url: args.url, screenshot: shot }, null, 2) },
        ],
      };
    }

    // All remaining touch/AX actions go through our running XCUITest Touch Bridge
    let bridge = getActiveIosBridge(args.udid);
    if (!bridge || !bridge.isRunning()) {
      const targetBid = args.bundleId || sessionData?.iosTarget?.bundleId || "com.apple.mobilesafari";
      const started = await startOrReuseIosBridge({
        udid: args.udid,
        bundleId: targetBid,
        pluginRoot: PLUGIN_ROOT,
        dataDir: DATA_DIR,
      });
      bridge = started.bridge;
    }

    const params: Record<string, unknown> = {
      ...(args.bundleId ? { bundleId: args.bundleId } : {}),
      ...(args.x !== undefined ? { x: args.x } : {}),
      ...(args.y !== undefined ? { y: args.y } : {}),
      ...(args.normalized !== undefined ? { normalized: args.normalized } : {}),
      ...(args.label !== undefined ? { label: args.label } : {}),
      ...(args.identifier !== undefined ? { identifier: args.identifier } : {}),
      ...(args.index !== undefined ? { index: args.index } : {}),
      ...(args.direction !== undefined ? { direction: args.direction } : {}),
      ...(args.fromX !== undefined ? { fromX: args.fromX } : {}),
      ...(args.fromY !== undefined ? { fromY: args.fromY } : {}),
      ...(args.toX !== undefined ? { toX: args.toX } : {}),
      ...(args.toY !== undefined ? { toY: args.toY } : {}),
      ...(args.duration !== undefined ? { duration: args.duration } : {}),
      ...(args.count !== undefined ? { count: args.count } : {}),
      ...(args.intervalMs !== undefined ? { intervalMs: args.intervalMs } : {}),
      ...(args.holdDuration !== undefined ? { holdDuration: args.holdDuration } : {}),
      ...(args.dropEarlyRatio !== undefined ? { dropEarlyRatio: args.dropEarlyRatio } : {}),
      ...(args.scale !== undefined ? { scale: args.scale } : {}),
      ...(args.velocity !== undefined ? { velocity: args.velocity } : {}),
      ...(args.rotation !== undefined ? { rotation: args.rotation } : {}),
      ...(args.text !== undefined ? { text: args.text } : {}),
      ...(args.clearFirst !== undefined ? { clearFirst: args.clearFirst } : {}),
      ...(args.submit !== undefined ? { submit: args.submit } : {}),
      ...(args.key !== undefined ? { key: args.key } : {}),
      ...(args.orientation !== undefined ? { orientation: args.orientation } : {}),
    };

    const resolvedTouchProfile =
      args.touchProfile || (sessionData?.touchProfile === "child" || sessionData?.preset === "kids-ipad" ? "child" : "adult");
    const resolvedChildAge = args.childAge ?? sessionData?.childAge ?? 7;
    const resolvedChildMotorNoise =
      args.childMotorNoise !== undefined ? args.childMotorNoise : resolvedTouchProfile === "child";

    const execRes = await executeSafeIosTouchAction({
      bridge,
      action: args.action,
      params,
      policy,
      actorIntent: args.actorIntent,
      recipientEmails: args.recipientEmails,
      targetUrl: args.url,
      touchProfile: resolvedTouchProfile,
      childAge: resolvedChildAge,
      childMotorNoise: resolvedChildMotorNoise,
      childMotorSigmaPt: args.childMotorSigmaPt,
      seed: args.seed,
    });

    if (execRes.blocked) {
      logSafetyBlock(
        execRes.safetyCheck.categories,
        execRes.safetyCheck.violations.map((v) => v.reason).join(" | "),
        args.actorIntent || `${args.action} ${args.label || ""}`.trim(),
      );
      return { content: [{ type: "text", text: JSON.stringify(execRes, null, 2) }] };
    }

    let postScreenshot: Record<string, unknown> | null = null;
    if (args.screenshotPath && args.action !== "snapshot_ax") {
      if (args.settleMs > 0) await new Promise((r) => setTimeout(r, args.settleMs));
      postScreenshot = await captureIosScreenshot(args.udid, args.screenshotPath);
    }
    if (absSession) registerSession(absSession);

    return {
      content: [
        {
          type: "text",
          text: JSON.stringify(
            {
              blocked: false,
              action: args.action,
              touchProfile: resolvedTouchProfile,
              result: execRes.result,
              inspectedTarget: execRes.inspectedTarget,
              motorNoise: execRes.motorNoise,
              kidReadabilityAudit: execRes.kidReadabilityAudit,
              screenshot: postScreenshot,
              safetyCheck: execRes.safetyCheck,
            },
            null,
            2,
          ),
        },
      ],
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

process.on("SIGINT", () => {
  void stopAllIosBridges().finally(() => process.exit(0));
});
process.on("SIGTERM", () => {
  void stopAllIosBridges().finally(() => process.exit(0));
});

const transport = new StdioServerTransport();
await server.connect(transport);
