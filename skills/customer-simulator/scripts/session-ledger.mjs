#!/usr/bin/env node
/**
 * Customer Simulator v3.1 — Live Session Ledger, Persona Grounding, A/B Diff & Realism Auditor
 * Zero-dependency Node.js CLI (Node 20+) tracking:
 *   - Two-role Isolated Actor/Observer structured notes:
 *     CHURN, BUG, UX, COPY, UI, GAP, HACK (workaround), MODEL (mental_model), DIARY, WIN
 *   - Grounded Persona Memory Card builder (`build-persona-card` + `--grounding-file`)
 *   - Mission-scoped Task Frustration (0-100 with 30% carryover) + slow-moving Trust (0-100)
 *     + Perceived Value (0-100) with persona-calibrated abandonment thresholds
 *   - Task Wayfinding, Wrong Turns & Post-Task SEQ (Single Ease Question 1-7)
 *   - Deterministic 10-item Brooke SUS (0-100) computation from Likert responses
 *   - Expanded Assistant-Bias, Ownership-Leak & Jargon Quote Realism Linter
 *   - URL-aware Multi-Persona Panel Convergence merging (`merge-panel`)
 *   - Blinded A/B & Before/After Run Diffing (`compare-runs` — Agent A/B pattern)
 *   - Realism-audited validation (`validate`) & Phase 4 /plan Handoff Manifest
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const VALID_TYPES = new Set([
  "churn_point",
  "bug",
  "confusion",
  "wording",
  "design",
  "missing_feature",
  "workaround",
  "mental_model",
  "workflow_mismatch",
  "thought",
  "delight",
]);

const VALID_FEEDBACK_CATEGORIES = new Set([
  "ui_navigation",
  "copywriting",
  "features",
  "workflow",
]);

const VALID_UNDERSTOOD = new Set(["yes", "partial", "no"]);
const VALID_FEATURE_STATUS = new Set(["missing", "unfound"]);

const VALID_SEVERITIES = new Set(["blocker", "high", "medium", "low", "info"]);
const VALID_SERVICE_STATUSES = new Set([
  "passed",
  "friction",
  "broken",
  "blocked",
  "skipped",
]);
const VALID_TURN_OUTCOMES = new Set([
  "completed",
  "workaround",
  "abandoned",
  "blocked",
]);
const VALID_WOULD_BUY = new Set(["yes", "maybe", "not-yet"]);
const VALID_URGENCY = new Set(["low", "medium", "high"]);

const ID_PREFIX = {
  churn_point: "CHURN",
  bug: "BUG",
  confusion: "UX",
  wording: "COPY",
  design: "UI",
  missing_feature: "GAP",
  workaround: "HACK",
  mental_model: "MODEL",
  workflow_mismatch: "FLOW",
  thought: "DIARY",
  delight: "WIN",
};

function inferFeedbackCategory(type, explicitCategory) {
  if (explicitCategory && VALID_FEEDBACK_CATEGORIES.has(explicitCategory)) {
    return explicitCategory;
  }
  switch (type) {
    case "design":
    case "confusion":
      return "ui_navigation";
    case "wording":
      return "copywriting";
    case "missing_feature":
    case "workaround":
      return "features";
    case "workflow_mismatch":
    case "mental_model":
    case "bug":
    case "churn_point":
      return "workflow";
    default:
      return "";
  }
}

const SEVERITY_RANK = {
  blocker: 0,
  high: 1,
  medium: 2,
  low: 3,
  info: 4,
};

const DEFAULT_MODULES = [
  "persona-engine",
  "ux-clarity-audit",
  "bug-hunter",
  "feature-gap-radar",
  "session-recorder",
  "browser-drivers",
  "plan-handoff",
];

// Canonical 10-item System Usability Scale (Brooke, 1996)
const SUS_ITEMS = [
  "I think that I would like to use this system frequently.",
  "I found the system unnecessarily complex.",
  "I thought the system was easy to use.",
  "I think that I would need the support of a technical person to be able to use this system.",
  "I found the various functions in this system were well integrated.",
  "I thought there was too much inconsistency in this system.",
  "I would imagine that most people would learn to use this system very quickly.",
  "I found the system very cumbersome to use.",
  "I felt very confident using the system.",
  "I needed to learn a lot of things before I could get going with this system.",
];

// Terms a real non-technical customer almost never says verbatim in think-aloud quotes
const QUOTE_JARGON_PATTERNS = [
  { label: "DOM", re: /\bDOM\b/ },
  { label: "HTTP/status code", re: /\bHTTP\b|\b500\s*error\b|\b404\s*error\b|\b4xx\b|\b5xx\b/i },
  { label: "API/payload/JSON", re: /\bAPI\b|\bpayload\b|\bJSON\b|\bhydration\b|\blocalStorage\b/i },
  { label: "UX insider term", re: /\bCTA\b|\baffordance\b|\bviewport\b|\bresponsive\b|\bbreadcrumb\b|\bhover state\b|\bcard heights?\b|\bvisual hierarchy\b|\bonboarding flow\b|\bfriction point\b|\bcall to action\b/i },
  { label: "dev UI jargon", re: /\btoast\b|\bmodal\b|\bpadding\b|\bCSS\b|\bvalidation error\b|\bOAuth token\b/i },
];

// Formulaic AI-customer clichés to discourage in raw Actor quotes
const AI_CLICHE_PATTERNS = [
  { label: "formulaic 'I wonder why it doesn't'", re: /\bI wonder why it doesn'?t\b/i },
  { label: "theatrical 'Wait, what on earth'", re: /\bWait,\s*what on earth\b/i },
  { label: "AI exclamation 'Oh wow'", re: /\bOh wow\b/i },
  { label: "meta-simulation disclaimer", re: /\bif I were a real paying customer\b|\bcontinuing only to finish the audit\b/i },
];

// Subtle RLHF "Assistant Bias" & social-sycophancy diplomatic hedges (UserLM-2.0 & ELEPHANT)
const ASSISTANT_BIAS_PATTERNS = [
  { label: "diplomatic hedge ('While ... generally/clean')", re: /\bwhile\b[^.?!]{0,60}\b(generally|intuitive|clean|nice|solid|great)\b/i },
  { label: "assistant suggestion ('it would/might be helpful')", re: /\bit (would|might) be (helpful|nice|useful|beneficial) (if|to)\b/i },
  { label: "corporate UX praise", re: /\b(generally intuitive|user-friendly|well-organized|well-structured|streamlined|seamless experience|thoughtfully designed|clean interface|clearer indication|enhance the experience)\b/i },
  { label: "polite RLHF softener", re: /\bI appreciate (that|how)\b|\boverall,?\s+(this|it|the app)\b/i },
];

// Broken ownership-blind framing (signals Actor knows the requester built the app -> social sycophancy!)
const OWNERSHIP_LEAK_PATTERNS = [
  { label: "ownership leak ('your app' / 'the user's app')", re: /\b(your app|the user'?s app|you built|the developer'?s)\b/i },
];

function defaultMeterDeltas(type, severity) {
  if (type === "churn_point") return { frustration: 0, trust: 0, value: 0 };
  if (type === "thought") return { frustration: 0, trust: 0, value: 0 };
  if (type === "delight") return { frustration: -12, trust: 6, value: 12 };
  if (type === "workaround") {
    if (severity === "blocker" || severity === "high") {
      return { frustration: 18, trust: -6, value: -6 };
    }
    return { frustration: 10, trust: -3, value: -3 };
  }
  if (type === "mental_model") {
    if (severity === "blocker" || severity === "high") {
      return { frustration: 14, trust: -12, value: -4 };
    }
    if (severity === "medium") return { frustration: 8, trust: -6, value: -2 };
    return { frustration: 0, trust: 0, value: 0 };
  }
  if (type === "workflow_mismatch") {
    if (severity === "blocker") return { frustration: 28, trust: -20, value: -10 };
    if (severity === "high") return { frustration: 18, trust: -12, value: -6 };
    if (severity === "medium") return { frustration: 10, trust: -6, value: -3 };
    return { frustration: 4, trust: -2, value: 0 };
  }
  if (type === "missing_feature") {
    if (severity === "high" || severity === "blocker") {
      return { frustration: 8, trust: -2, value: -10 };
    }
    if (severity === "medium") return { frustration: 4, trust: 0, value: -5 };
    return { frustration: 0, trust: 0, value: -1 };
  }
  if (type === "bug") {
    if (severity === "blocker") return { frustration: 32, trust: -24, value: -12 };
    if (severity === "high") return { frustration: 20, trust: -14, value: -8 };
    if (severity === "medium") return { frustration: 10, trust: -6, value: -3 };
    return { frustration: 4, trust: -2, value: 0 };
  }
  if (type === "confusion") {
    if (severity === "blocker") return { frustration: 26, trust: -14, value: -10 };
    if (severity === "high") return { frustration: 16, trust: -8, value: -6 };
    if (severity === "medium") return { frustration: 9, trust: -3, value: -2 };
    return { frustration: 3, trust: -1, value: 0 };
  }
  if (type === "wording") {
    if (severity === "blocker") return { frustration: 18, trust: -20, value: -8 };
    if (severity === "high") return { frustration: 12, trust: -12, value: -5 };
    if (severity === "medium") return { frustration: 6, trust: -4, value: -2 };
    return { frustration: 2, trust: -1, value: 0 };
  }
  if (type === "design") {
    if (severity === "blocker") return { frustration: 22, trust: -10, value: -6 };
    if (severity === "high") return { frustration: 12, trust: -5, value: -4 };
    if (severity === "medium") return { frustration: 5, trust: -2, value: -1 };
    return { frustration: 1, trust: 0, value: 0 };
  }
  return { frustration: 0, trust: 0, value: 0 };
}

function clamp(n, min, max) {
  return Math.max(min, Math.min(max, n));
}

function fail(msg) {
  console.error(`Error: ${msg}`);
  process.exit(1);
}

function parseArgs(argv) {
  const positional = [];
  const flags = {};
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    if (token.startsWith("--")) {
      const eqIdx = token.indexOf("=");
      if (eqIdx !== -1) {
        const key = token.slice(2, eqIdx);
        flags[key] = token.slice(eqIdx + 1);
      } else {
        const key = token.slice(2);
        const next = argv[i + 1];
        if (next === undefined || (next.startsWith("--") && isNaN(Number(next)))) {
          flags[key] = true;
        } else {
          flags[key] = next;
          i += 1;
        }
      }
    } else {
      positional.push(token);
    }
  }
  return { positional, flags };
}

function nowIso() {
  return new Date().toISOString();
}

function escapeTable(val) {
  return String(val ?? "")
    .replace(/\r?\n/g, " ")
    .replace(/\|/g, "\\|")
    .trim();
}

function toFileUrl(filePath) {
  const abs = path.resolve(filePath);
  const encoded = abs
    .split(path.sep)
    .map((seg, idx) => (idx === 0 && seg === "" ? "" : encodeURIComponent(seg)))
    .join("/");
  return `file://${encoded.startsWith("/") ? encoded : `/${encoded}`}`;
}

function formatScreenshotLink(screenshotPath, sessionFilePath) {
  if (!screenshotPath) return "";
  const resolved = path.isAbsolute(screenshotPath)
    ? screenshotPath
    : path.resolve(path.dirname(sessionFilePath), screenshotPath);
  const label = path.basename(resolved);
  return `[${label}](${toFileUrl(resolved)})`;
}

function lintQuoteRealism(quote, type) {
  const warnings = [];
  for (const pat of QUOTE_JARGON_PATTERNS) {
    if (pat.re.test(quote)) {
      warnings.push(
        `Quote contains non-customer jargon (${pat.label}) — move technical terms to --actual`,
      );
    }
  }
  for (const pat of AI_CLICHE_PATTERNS) {
    if (pat.re.test(quote)) {
      warnings.push(
        `Quote uses formulaic AI phrasing (${pat.label}) — rewrite in natural fragmented human speech`,
      );
    }
  }
  for (const pat of ASSISTANT_BIAS_PATTERNS) {
    if (pat.re.test(quote)) {
      warnings.push(
        `Assistant-bias tell detected (${pat.label}) — real users don't speak in diplomatic UX hedges`,
      );
    }
  }
  for (const pat of OWNERSHIP_LEAK_PATTERNS) {
    if (pat.re.test(quote)) {
      warnings.push(
        `Ownership-framing leak (${pat.label}) — Actor must treat app as an unrelated third-party tool`,
      );
    }
  }
  if (quote.length > 260) {
    warnings.push(
      `Quote is ${quote.length} chars (reads like a written essay rather than live think-aloud) — keep spoken quotes brief & natural`,
    );
  }
  const clauseBreaks = (quote.match(/;|—/g) || []).length;
  if (clauseBreaks >= 3) {
    warnings.push(
      "Quote has 3+ semicolon/em-dash clauses — overly polished written syntax for spoken human think-aloud",
    );
  }
  if (type === "missing_feature" && quote.length > 220) {
    warnings.push(
      "Missing-feature quote reads like a polished spec — keep customer quote raw and brief",
    );
  }
  return warnings;
}

function computeSusFromItems(rawItems) {
  const parts = String(rawItems)
    .split(/[,\s]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (parts.length !== 10) {
    fail(`--sus-items requires exactly 10 comma-separated ratings (1-5); got ${parts.length}`);
  }
  const nums = parts.map((p, idx) => {
    const n = Number(p);
    if (!Number.isInteger(n) || n < 1 || n > 5) {
      fail(`Invalid SUS item #${idx + 1} ("${p}"). Expected integer 1-5.`);
    }
    return n;
  });
  let sum = 0;
  for (let i = 0; i < 10; i += 1) {
    sum += i % 2 === 0 ? nums[i] - 1 : 5 - nums[i];
  }
  return {
    items: nums,
    score: Math.round(sum * 2.5 * 10) / 10,
  };
}

function canonicalAreaBucket(cleaned) {
  if (/\b(invoice|invoicing|billing|payment|checkout|money|plan|pricing)\b/.test(cleaned)) {
    return "billing-invoicing";
  }
  if (/\b(form|forms|inquiry|questionnaire|lead)\b/.test(cleaned)) return "forms-leads";
  if (/\b(calendar|booking|schedule|session|availability)\b/.test(cleaned)) {
    return "calendar-booking";
  }
  if (/\b(onboard|onboarding|setup|wizard|welcome)\b/.test(cleaned)) return "onboarding";
  if (/\b(sign ?up|login|auth|register|account)\b/.test(cleaned)) return "auth-signup";
  if (/\b(gallery|galleries|photo|proof|print)\b/.test(cleaned)) return "galleries";
  if (/\b(setting|settings|brand|profile|team|permission)\b/.test(cleaned)) return "settings";
  if (/\b(home|dashboard|overview|landing)\b/.test(cleaned)) return "home-dashboard";
  return cleaned || "general";
}

function normalizeRouteKey(urlStr, areaStr) {
  if (urlStr) {
    try {
      const u = new URL(urlStr);
      const segments = u.pathname
        .split("/")
        .filter(Boolean)
        .map((seg) =>
          /^[0-9]+$/.test(seg) || /^[0-9a-f-]{8,}$/i.test(seg) ? ":id" : seg.toLowerCase(),
        );
      if (segments.length > 0) {
        return {
          key: `route:/${segments[0]}`,
          label: `/${segments[0]} (${areaStr || segments[0]})`,
          route: `/${segments.join("/")}`,
        };
      }
      return {
        key: "route:/",
        label: `/ (${areaStr || "Home / Landing"})`,
        route: "/",
      };
    } catch {
      // fall through
    }
  }
  const cleaned = String(areaStr || "General")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
  const canonical = canonicalAreaBucket(cleaned);
  return {
    key: `area:${canonical}`,
    label: areaStr || "General",
    route: "",
  };
}

function ingestGroundingFile(filePath, outDir) {
  const abs = path.resolve(String(filePath));
  if (!fs.existsSync(abs)) fail(`Grounding file not found: ${abs}`);
  const raw = fs.readFileSync(abs, "utf8").trim();
  const excerpt = raw.length > 6000 ? `${raw.slice(0, 6000)}\n\n...[truncated for actor context]` : raw;
  const dest = path.join(outDir, "GROUNDING_EXCERPTS.md");
  fs.writeFileSync(
    dest,
    `# Real-User Grounding Excerpts\n\n_Source: ${path.basename(abs)}_\n\n${excerpt}\n`,
    "utf8",
  );
  return { sourceFile: abs, savedTo: dest, charCount: raw.length, excerpt };
}

function ensureState(data) {
  if (!data.meters) {
    data.meters = {
      patienceBudget: 75,
      frustrationThreshold: 75,
      taskFrustration: 0,
      peakFrustration: 0,
      initialTrust: 80,
      trust: 80,
      minTrust: 80,
      trustChurnThreshold: 25,
      initialValue: 50,
      perceivedValue: 50,
      minValue: 50,
      maxValue: 50,
      missionAbandonAlerted: false,
      trustChurnAlerted: false,
      totalAbandonAlerts: 0,
    };
  } else if (data.meters.taskFrustration === undefined) {
    const budget = data.meters.initialPatience ?? 75;
    data.meters.patienceBudget = budget;
    data.meters.frustrationThreshold = budget;
    data.meters.taskFrustration = clamp(100 - (data.meters.patience ?? 100), 0, 100);
    data.meters.peakFrustration = clamp(100 - (data.meters.minPatience ?? 100), 0, 100);
    data.meters.trustChurnThreshold = data.meters.churnThreshold ?? 25;
    data.meters.initialValue = 50;
    data.meters.perceivedValue = 50;
    data.meters.minValue = 50;
    data.meters.maxValue = 50;
    data.meters.missionAbandonAlerted = Boolean(data.meters.churnAlerted);
    data.meters.trustChurnAlerted = Boolean(data.meters.churnAlerted);
    data.meters.totalAbandonAlerts = data.meters.churnAlerted ? 1 : 0;
  }
  if (!Array.isArray(data.missions)) data.missions = [];
  if (!Array.isArray(data.turns)) data.turns = [];
  if (!Array.isArray(data.services)) data.services = [];
  if (!Array.isArray(data.notes)) data.notes = [];
  return data.meters;
}

function evaluateAlerts(meters) {
  const abandonNow = meters.taskFrustration >= meters.frustrationThreshold;
  const trustChurnNow = meters.trust <= meters.trustChurnThreshold;
  const newlyTriggeredAbandon = abandonNow && !meters.missionAbandonAlerted;
  const newlyTriggeredTrustChurn = trustChurnNow && !meters.trustChurnAlerted;
  if (newlyTriggeredAbandon) {
    meters.missionAbandonAlerted = true;
    meters.totalAbandonAlerts += 1;
  }
  if (newlyTriggeredTrustChurn) {
    meters.trustChurnAlerted = true;
    meters.totalAbandonAlerts += 1;
  }
  return {
    abandonAlert: abandonNow,
    trustChurnAlert: trustChurnNow,
    churnAlert: abandonNow || trustChurnNow,
    newlyTriggeredAbandon,
    newlyTriggeredTrustChurn,
    newlyTriggeredChurn: newlyTriggeredAbandon || newlyTriggeredTrustChurn,
  };
}

function loadSession(sessionPath) {
  if (!sessionPath) fail("Missing required flag --session <path/to/session.json>");
  const abs = path.resolve(sessionPath);
  if (!fs.existsSync(abs)) fail(`Session file not found: ${abs}`);
  try {
    const data = JSON.parse(fs.readFileSync(abs, "utf8"));
    ensureState(data);
    return { abs, data };
  } catch (err) {
    fail(`Invalid JSON in ${abs}: ${err.message}`);
  }
}

function saveSession(absPath, data) {
  data.updatedAt = nowIso();
  fs.writeFileSync(absPath, `${JSON.stringify(data, null, 2)}\n`, "utf8");
}

function nextIdForType(session, type) {
  const prefix = ID_PREFIX[type];
  const count = session.notes.filter((n) => n.type === type).length + 1;
  return `${prefix}-${String(count).padStart(3, "0")}`;
}

function severityBadge(sev) {
  switch (sev) {
    case "blocker":
      return "BLOCKER";
    case "high":
      return "HIGH";
    case "medium":
      return "MEDIUM";
    case "low":
      return "LOW";
    default:
      return "INFO";
  }
}

function gapTierLabel(sev) {
  if (sev === "blocker" || sev === "high") return "Table Stakes (High Expectation)";
  if (sev === "medium") return "High-Value Win";
  return "Nice-to-Have Polish";
}

function susBand(sus) {
  if (sus === null || sus === undefined) return "Not Rated";
  if (sus >= 85) return "Excellent";
  if (sus >= 75) return "Good";
  if (sus >= 68) return "Average";
  if (sus >= 50) return "Poor / Below Average";
  return "Awful / High Abandonment";
}

function averageSeq(turns) {
  const rated = (turns || []).filter((t) => typeof t.seq === "number");
  if (rated.length === 0) return null;
  const avg = rated.reduce((acc, t) => acc + t.seq, 0) / rated.length;
  return Math.round(avg * 100) / 100;
}

function parseOptionalNumber(name, raw, min = -Infinity, max = Infinity) {
  if (raw === undefined || raw === null || raw === "") return null;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < min || n > max) {
    fail(`Invalid --${name} "${raw}". Expected number between ${min} and ${max}.`);
  }
  return n;
}

function cmdInit(flags) {
  const outDir = flags.out ? path.resolve(String(flags.out)) : null;
  if (!outDir) fail("init requires --out <directory>");
  const iosUdid = String(flags["ios-udid"] || "").trim();
  const iosBundleId = String(flags["ios-bundle-id"] || "").trim();
  const iosDeviceName = String(flags["ios-device-name"] || "").trim();
  const rawUrl = String(flags.url || "").trim() || (iosBundleId ? `ios://${iosBundleId}` : "");
  if (!rawUrl) fail("init requires --url <starting-url> (or --ios-bundle-id <bundle-id>)");

  const preset = String(flags.preset || "custom");
  const persona = String(flags.persona || "Non-Technical Customer");
  const touchProfile = String(
    flags["touch-profile"] || (preset === "kids-ipad" ? "child" : "adult"),
  ).trim().toLowerCase() === "child"
    ? "child"
    : "adult";
  const childAge =
    parseOptionalNumber("child-age", flags["child-age"], 4, 12) ?? (touchProfile === "child" ? 7 : null);
  const driver = String(
    flags.driver || (iosUdid || iosBundleId || preset === "ios-app" || preset === "kids-ipad" ? "ios-simulator" : "browser-subagent"),
  );
  const actorIsolation = String(flags["actor-isolation"] || "isolated-subagent").trim();
  const variantLabel = String(flags["variant-label"] || "").trim();
  const patienceBudget = clamp(
    parseOptionalNumber(
      "patience-budget",
      flags["patience-budget"] ?? flags.patience,
      30,
      100,
    ) ?? 75,
    30,
    100,
  );
  const initialTrust = clamp(
    parseOptionalNumber("trust", flags.trust, 20, 100) ?? 80,
    20,
    100,
  );
  const initialValue = clamp(
    parseOptionalNumber("value", flags.value, 0, 100) ?? 50,
    0,
    100,
  );
  const viewport = String(flags.viewport || "1440x900").trim();
  const grounding = String(flags.grounding || "").trim();
  const modules =
    typeof flags.modules === "string" && flags.modules.trim()
      ? flags.modules
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
      : [...DEFAULT_MODULES];

  fs.mkdirSync(path.join(outDir, "screenshots"), { recursive: true });

  let groundingFileInfo = null;
  if (flags["grounding-file"]) {
    groundingFileInfo = ingestGroundingFile(flags["grounding-file"], outDir);
  }

  const allowEmailRequested = flags["allow-email"] === true || String(flags["allow-email"] || "").toLowerCase() === "true";
  const approvedEmails = String(flags["approved-emails"] || "")
    .split(",")
    .map((e) => e.trim().toLowerCase())
    .filter((e) => /^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$/.test(e));
  if (allowEmailRequested && approvedEmails.length === 0) {
    fail(
      'Safety policy error: --allow-email requires at least one valid address in --approved-emails "<a@example.com,b@example.com>" (fail-closed).',
    );
  }
  const hostSet = new Set();
  try {
    const parsedU = new URL(rawUrl);
    if (parsedU.protocol === "http:" || parsedU.protocol === "https:") {
      const h = parsedU.hostname.toLowerCase();
      if (h) hostSet.add(h);
    }
  } catch {
    // ignore relative/non-standard URLs
  }
  for (const rawH of String(flags["allowed-hosts"] || "").split(",")) {
    const cleaned = rawH.trim().toLowerCase().replace(/^https?:\/\//, "").split("/")[0].split(":")[0];
    if (cleaned) hostSet.add(cleaned);
  }
  const bundleSet = new Set();
  if (iosBundleId) bundleSet.add(iosBundleId.toLowerCase());
  for (const rawB of String(flags["allowed-bundle-ids"] || "").split(",")) {
    const cleaned = rawB.trim().toLowerCase();
    if (cleaned) bundleSet.add(cleaned);
  }
  const safetyPolicy = {
    allowEmail: allowEmailRequested && approvedEmails.length > 0,
    approvedEmails: [...new Set(approvedEmails)].sort(),
    allowPayments: false,
    allowDelete: false,
    allowCodeModification: false,
    allowOutboundComms: false,
    allowPublicPublish: false,
    allowAccountSecurityMutations: false,
    allowLegalFinancialCommitments: false,
    allowedHosts: [...hostSet],
    allowedBundleIds: [...bundleSet],
  };

  const startedAt = nowIso();
  const sessionFile = path.join(outDir, "session.json");
  const notesFile = path.join(outDir, "CUSTOMER_NOTES.md");

  const session = {
    schemaVersion: 3,
    skillVersion: "3.2",
    startedAt,
    updatedAt: startedAt,
    preset,
    targetUrl: rawUrl,
    touchProfile,
    childAge,
    iosTarget: iosUdid || iosBundleId ? { udid: iosUdid, bundleId: iosBundleId, deviceName: iosDeviceName } : null,
    variantLabel,
    viewport,
    persona,
    driver,
    actorIsolation,
    grounding,
    groundingFile: groundingFileInfo ? groundingFileInfo.savedTo : "",
    personaCardFile: "",
    modules,
    safetyPolicy,
    safetyEvents: [],
    meters: {
      patienceBudget,
      frustrationThreshold: patienceBudget,
      taskFrustration: 0,
      peakFrustration: 0,
      initialTrust,
      trust: initialTrust,
      minTrust: initialTrust,
      trustChurnThreshold: 25,
      initialValue,
      perceivedValue: initialValue,
      minValue: initialValue,
      maxValue: initialValue,
      missionAbandonAlerted: false,
      trustChurnAlerted: false,
      totalAbandonAlerts: 0,
    },
    activeMissionId: null,
    missions: [],
    scores: null,
    turns: [],
    services: [],
    notes: [],
  };

  saveSession(sessionFile, session);

  const header = [
    `# Live Customer Simulation Notes (v3.1 — Isolated Actor / Silent Observer Ledger)`,
    ``,
    `- **Started:** ${startedAt}`,
    `- **Preset:** \`${preset}\`${variantLabel ? ` · **Blinded Variant:** \`${variantLabel}\`` : ""}`,
    `- **Target URL:** ${session.targetUrl}`,
    `- **Viewport:** \`${viewport}\``,
    `- **Persona:** ${persona}`,
    `- **Browser Driver:** \`${driver}\` · **Actor Isolation:** \`${actorIsolation}\``,
    `- **Behavioral Economics:** Task Frustration \`0/${patienceBudget}\` (Abandon \`>= ${patienceBudget}\`) · Trust \`${initialTrust}/100\` (Churn \`<= 25\`) · Perceived Value \`${initialValue}/100\``,
    ...(grounding ? [`- **Real-User Grounding:** ${grounding}`] : []),
    ...(groundingFileInfo
      ? [`- **Grounding Excerpts:** [GROUNDING_EXCERPTS.md](${toFileUrl(groundingFileInfo.savedTo)}) (${groundingFileInfo.charCount} chars)`]
      : []),
    `- **Active Modules:** ${modules.map((m) => `\`${m}\``).join(", ")}`,
    ``,
    `---`,
    ``,
  ].join("\n");

  fs.writeFileSync(notesFile, header, "utf8");

  console.log(
    JSON.stringify(
      {
        status: "initialized",
        schemaVersion: 3,
        skillVersion: "3.1",
        runDir: outDir,
        sessionFile,
        notesFile,
        groundingFile: session.groundingFile || null,
        screenshotsDir: path.join(outDir, "screenshots"),
        meters: session.meters,
      },
      null,
      2,
    ),
  );
}

function cmdBuildPersonaCard(flags) {
  const { abs, data } = loadSession(flags.session);
  const runDir = path.dirname(abs);
  const cardPath = path.join(runDir, "PERSONA_MEMORY.md");

  let groundingBlock = "";
  if (flags["grounding-file"]) {
    const info = ingestGroundingFile(flags["grounding-file"], runDir);
    data.groundingFile = info.savedTo;
    groundingBlock = info.excerpt;
  } else if (data.groundingFile && fs.existsSync(data.groundingFile)) {
    groundingBlock = fs.readFileSync(data.groundingFile, "utf8").trim();
  }

  const name = String(flags.name || data.persona || "Everyday Customer").trim();
  const role = String(flags.role || "Small business owner / everyday customer").trim();
  const domainLiteracy = String(flags["domain-literacy"] || "practitioner").trim();
  const techFluency = String(flags["tech-fluency"] || "everyday-consumer").trim();
  const readingDepth = String(flags["reading-depth"] || "low (skims headings & big buttons)").trim();
  const riskAversion = String(flags["risk-aversion"] || "high on money, deleting work, and emailing real people").trim();
  const urgency = String(flags.urgency || "medium — busy between real tasks").trim();
  const switchingTrigger = String(
    flags["switching-trigger"] || "Heard about this tool from a search/link and checking whether it actually beats what I already use.",
  ).trim();
  const priorTools = String(flags["prior-tools"] || "Gmail, Google Calendar, spreadsheets, Canva").trim();
  const dailyFrustrations = String(
    flags["daily-frustrations"] || "Hates re-typing the same info twice, hates surprise charges, hates feeling dumb when buttons aren't clear.",
  ).trim();
  const moneyAnxieties = String(
    flags["money-anxieties"] || "Doesn't want to get locked into an annual bill or accidentally charge/email a client without seeing a preview.",
  ).trim();
  const samplePhrases = String(flags["sample-phrases"] || "").trim();

  // Strictly ownership-blind memory card — safe to hand directly to isolated customer-actor subagent!
  const lines = [
    `# Who You Are Today (Personal Context & Memory)`,
    ``,
    `You just opened an unfamiliar website someone mentioned online or via a search result. You have **no connection or loyalty** to whoever built it, you owe them zero compliments, and you're only going to keep using it if it actually saves you time without stressing you out.`,
    ``,
    `- **Name & Day Job:** ${name} — ${role}`,
    `- **Domain Knowledge vs. Tech Comfort:** Domain literacy \`${domainLiteracy}\` · Tech comfort \`${techFluency}\``,
    `- **How You Read Screens:** ${readingDepth}`,
    `- **Your Patience Limit:** Abandon threshold \`${data.meters.frustrationThreshold}/100\` · Starting trust \`${data.meters.initialTrust}/100\``,
    `- **What Makes You Nervous:** ${riskAversion}`,
    `- **Current Situation / Urgency:** ${urgency}`,
    `- **Why You're Looking Today:** ${switchingTrigger}`,
    `- **Tools You Already Know by Heart:** ${priorTools}`,
    `- **Everyday Annoyances You Carry In:** ${dailyFrustrations}`,
    `- **Money & Trust Guardrails:** ${moneyAnxieties}`,
  ];
  if (samplePhrases) {
    lines.push(`- **How You Actually Talk:** ${samplePhrases}`);
  }
  if (data.grounding) {
    lines.push(`- **Real-World Background Notes:** ${data.grounding}`);
  }
  if (groundingBlock) {
    lines.push(
      ``,
      `## Real People Like You (Grounded Memories & Past Complaints)`,
      `Internalize the vocabulary, skepticism, and real-world expectations below as lived experience — do NOT quote them robotically:`,
      ``,
      groundingBlock,
    );
  }
  lines.push("");

  fs.writeFileSync(cardPath, lines.join("\n"), "utf8");
  data.personaCardFile = cardPath;
  saveSession(abs, data);

  console.log(
    JSON.stringify(
      {
        status: "persona_card_built",
        personaCardFile: cardPath,
        hasGroundingExcerpts: Boolean(groundingBlock),
      },
      null,
      2,
    ),
  );
}

function cmdStartMission(flags) {
  const { abs, data } = loadSession(flags.session);
  const meters = ensureState(data);
  const title = String(flags.title || "").trim();
  const goal = String(flags.goal || "").trim();
  const urgency = String(flags.urgency || "medium").trim();
  const context = String(flags.context || "").trim();
  if (!title) fail('start-mission requires --title "<short mission name>"');
  if (!goal) fail('start-mission requires --goal "<real-world job to be done>"');
  if (!VALID_URGENCY.has(urgency)) {
    fail(`Invalid --urgency "${urgency}". Expected: ${[...VALID_URGENCY].join(", ")}`);
  }

  const prevFrustration = meters.taskFrustration;
  meters.taskFrustration = Math.round(prevFrustration * 0.3);
  meters.missionAbandonAlerted = false;

  const id = `MISSION-${String(data.missions.length + 1).padStart(3, "0")}`;
  const mission = {
    id,
    startedAt: nowIso(),
    title,
    goal,
    urgency,
    context,
    frustrationAtStart: meters.taskFrustration,
    trustAtStart: meters.trust,
  };
  data.missions.push(mission);
  data.activeMissionId = id;
  saveSession(abs, data);

  const notesFile = path.join(path.dirname(abs), "CUSTOMER_NOTES.md");
  fs.appendFileSync(
    notesFile,
    `## [${id}] Mission: ${title} _(Urgency: ${urgency})_\n- **Customer Goal:** ${goal}${context ? `\n- **Situational Context:** ${context}` : ""}\n- **Meters Entering Mission:** Task Frustration \`${meters.taskFrustration}/${meters.frustrationThreshold}\` _(decayed from ${prevFrustration})_ · Trust \`${meters.trust}/100\` · Value \`${meters.perceivedValue}/100\`\n\n`,
    "utf8",
  );

  console.log(
    JSON.stringify(
      {
        status: "mission_started",
        mission,
        meters: {
          taskFrustration: meters.taskFrustration,
          frustrationThreshold: meters.frustrationThreshold,
          trust: meters.trust,
          perceivedValue: meters.perceivedValue,
        },
      },
      null,
      2,
    ),
  );
}

function cmdLogNote(flags) {
  const { abs, data } = loadSession(flags.session);
  const meters = ensureState(data);
  const type = String(flags.type || "").trim();
  if (!VALID_TYPES.has(type)) {
    fail(`Invalid --type "${type}". Expected one of: ${[...VALID_TYPES].join(", ")}`);
  }

  const defaultSeverity =
    type === "churn_point"
      ? "blocker"
      : type === "thought" || type === "delight"
        ? "info"
        : "medium";
  const severity = String(flags.severity || defaultSeverity).trim();
  if (!VALID_SEVERITIES.has(severity)) {
    fail(`Invalid --severity "${severity}". Expected one of: ${[...VALID_SEVERITIES].join(", ")}`);
  }

  const quote = String(flags.quote || "").trim();
  const summary = String(flags.summary || "").trim();
  if (!quote) fail('log-note requires --quote "<raw first-person customer thought>"');
  if (!summary) fail('log-note requires --summary "<observer summary>"');

  const missingFeature = String(flags["missing-feature"] || "").trim();
  if (type === "missing_feature" && !missingFeature) {
    fail(
      'log-note with --type missing_feature requires --missing-feature "<plain-English capability>"',
    );
  }

  const assumed = String(flags.assumed || "").trim();
  const reality = String(flags.reality || "").trim();
  if (type === "mental_model" && !assumed) {
    fail(
      'log-note with --type mental_model requires --assumed "<what the customer believes happened or will happen>"',
    );
  }

  const clicked = String(flags.clicked || "").trim();
  const expectedOutcome = String(flags["expected-outcome"] || assumed || "").trim();
  const gotOutcome = String(flags["got-outcome"] || reality || "").trim();
  if (type === "workflow_mismatch" && (!clicked || !expectedOutcome || !gotOutcome)) {
    fail(
      'log-note with --type workflow_mismatch requires --clicked "<X>" --expected-outcome "<Y>" --got-outcome "<Z>"',
    );
  }

  const rawCategory = String(flags["feedback-category"] || "").trim();
  if (rawCategory && !VALID_FEEDBACK_CATEGORIES.has(rawCategory)) {
    fail(
      `Invalid --feedback-category "${rawCategory}". Expected one of: ${[...VALID_FEEDBACK_CATEGORIES].join(", ")}`,
    );
  }
  const feedbackCategory = inferFeedbackCategory(type, rawCategory);

  const understood = String(flags.understood || "").trim().toLowerCase();
  if (understood && !VALID_UNDERSTOOD.has(understood)) {
    fail(`Invalid --understood "${understood}". Expected one of: ${[...VALID_UNDERSTOOD].join(", ")}`);
  }

  const featureStatus = String(flags["feature-status"] || (type === "missing_feature" ? "missing" : "")).trim().toLowerCase();
  if (featureStatus && !VALID_FEATURE_STATUS.has(featureStatus)) {
    fail(`Invalid --feature-status "${featureStatus}". Expected one of: ${[...VALID_FEATURE_STATUS].join(", ")}`);
  }

  const copyExcerpt = String(flags["copy-excerpt"] || "").trim();
  const whereLooked = String(flags["where-looked"] || "").trim();
  const location = String(flags.location || flags.area || "General").trim();

  const defaults = defaultMeterDeltas(type, severity);
  const legacyPatience = parseOptionalNumber("patience-delta", flags["patience-delta"], -100, 100);
  const fDelta =
    parseOptionalNumber("frustration-delta", flags["frustration-delta"], -100, 100) ??
    (legacyPatience !== null ? -legacyPatience : defaults.frustration);
  const tDelta =
    parseOptionalNumber("trust-delta", flags["trust-delta"], -100, 100) ??
    defaults.trust;
  const vDelta =
    parseOptionalNumber("value-delta", flags["value-delta"], -100, 100) ??
    defaults.value;

  meters.taskFrustration = clamp(meters.taskFrustration + fDelta, 0, 100);
  meters.peakFrustration = Math.max(meters.peakFrustration, meters.taskFrustration);
  meters.trust = clamp(meters.trust + tDelta, 0, 100);
  meters.minTrust = Math.min(meters.minTrust, meters.trust);
  meters.perceivedValue = clamp(meters.perceivedValue + vDelta, 0, 100);
  meters.minValue = Math.min(meters.minValue, meters.perceivedValue);
  meters.maxValue = Math.max(meters.maxValue, meters.perceivedValue);

  const alerts = evaluateAlerts(meters);
  const quoteWarnings = lintQuoteRealism(quote, type);
  const latencyMs = parseOptionalNumber("latency-ms", flags["latency-ms"], 0, 600000);
  const latentState = String(flags["latent-state"] || "").trim();
  const missionId = String(flags.mission || data.activeMissionId || "").trim();

  const id = nextIdForType(data, type);
  const entry = {
    id,
    timestamp: nowIso(),
    missionId,
    type,
    feedbackCategory,
    severity,
    area: String(flags.area || "General").trim(),
    location,
    url: String(flags.url || "").trim(),
    latentState,
    quote,
    summary,
    clicked,
    expectedOutcome,
    gotOutcome,
    copyExcerpt,
    understood,
    featureStatus,
    whereLooked,
    repro: String(flags.repro || "").trim(),
    expected: String(flags.expected || "").trim(),
    actual: String(flags.actual || "").trim(),
    assumed,
    reality,
    missingFeature,
    latencyMs,
    screenshot: String(flags.screenshot || "").trim(),
    frustrationDelta: fDelta,
    trustDelta: tDelta,
    valueDelta: vDelta,
    frustrationAfter: meters.taskFrustration,
    trustAfter: meters.trust,
    valueAfter: meters.perceivedValue,
    quoteWarnings,
  };

  data.notes.push(entry);
  saveSession(abs, data);

  const notesFile = path.join(path.dirname(abs), "CUSTOMER_NOTES.md");
  const alertBanner = alerts.newlyTriggeredAbandon
    ? " · **TASK ABANDON THRESHOLD CROSSED!**"
    : alerts.newlyTriggeredTrustChurn
      ? " · **TRUST CHURN THRESHOLD CROSSED!**"
      : "";
  const fmtDelta = (d) => (d >= 0 ? `+${d}` : String(d));
  const lines = [
    `### [${entry.id}] ${entry.type.toUpperCase()} (${severityBadge(entry.severity)}) — ${entry.area}${entry.feedbackCategory ? ` · Category: \`${entry.feedbackCategory}\`` : ""}`,
    `- **Time:** ${entry.timestamp}${entry.missionId ? ` · **Mission:** \`${entry.missionId}\`` : ""}${entry.location ? ` · **Location:** ${entry.location}` : ""}${entry.url ? ` · **URL:** ${entry.url}` : ""}${entry.latencyMs !== null ? ` · **Latency:** \`${entry.latencyMs}ms\`` : ""}`,
    `- **Meters:** Task Frustration \`${entry.frustrationAfter}/${meters.frustrationThreshold}\` (${fmtDelta(fDelta)}) · Trust \`${entry.trustAfter}/100\` (${fmtDelta(tDelta)}) · Value \`${entry.valueAfter}/100\` (${fmtDelta(vDelta)})${alertBanner}`,
  ];
  if (entry.latentState) lines.push(`- **Actor Latent State:** _${entry.latentState}_`);
  lines.push(`- **Actor Raw Think-Aloud:** "${entry.quote}"`);
  lines.push(`- **Observer Summary:** ${entry.summary}`);
  if (entry.clicked || entry.expectedOutcome || entry.gotOutcome) {
    lines.push(
      `- **Workflow Expectation (X → Y vs. Z):** Clicked **${entry.clicked || "(see area)"}** · Expected **${entry.expectedOutcome || "—"}** · Got Instead **${entry.gotOutcome || "—"}**`,
    );
  }
  if (entry.copyExcerpt || entry.understood) {
    lines.push(
      `- **Copywriting Check:** ${entry.copyExcerpt ? `Text: "${entry.copyExcerpt}"` : ""}${entry.copyExcerpt && entry.understood ? " · " : ""}${entry.understood ? `Understood: \`${entry.understood.toUpperCase()}\`` : ""}`,
    );
  }
  if (entry.assumed) lines.push(`- **Customer Mental Model (Assumed):** ${entry.assumed}`);
  if (entry.reality) lines.push(`- **Verified Reality:** ${entry.reality}`);
  if (entry.missingFeature) {
    lines.push(
      `- **Feature / Sub-Feature (${(entry.featureStatus || "missing").toUpperCase()}):** ${entry.missingFeature}${entry.whereLooked ? ` · **Where Looked:** ${entry.whereLooked}` : ""}`,
    );
  }
  if (entry.repro) lines.push(`- **Steps to Reproduce:** ${entry.repro}`);
  if (entry.expected) lines.push(`- **Observer Notes / Suggested Direction:** ${entry.expected}`);
  if (entry.actual) lines.push(`- **Actual / Telemetry:** ${entry.actual}`);
  if (entry.screenshot) {
    lines.push(`- **Screenshot:** ${formatScreenshotLink(entry.screenshot, abs)}`);
  }
  lines.push("", "---", "");
  fs.appendFileSync(notesFile, `${lines.join("\n")}\n`, "utf8");

  console.log(
    JSON.stringify(
      {
        status: "logged",
        id: entry.id,
        type,
        feedbackCategory: entry.feedbackCategory,
        severity,
        taskFrustration: meters.taskFrustration,
        frustrationThreshold: meters.frustrationThreshold,
        trust: meters.trust,
        perceivedValue: meters.perceivedValue,
        ...alerts,
        quoteWarnings,
      },
      null,
      2,
    ),
  );
}

function cmdLogTurn(flags) {
  const { abs, data } = loadSession(flags.session);
  const meters = ensureState(data);

  const task = String(flags.task || "").trim();
  const goal = String(flags.goal || "").trim();
  const firstGuess = String(flags["first-guess"] || "").trim();
  const actualLocation = String(flags["actual-location"] || "").trim();
  const outcome = String(flags.outcome || "completed").trim();
  const wrongTurns = parseOptionalNumber("wrong-turns", flags["wrong-turns"], 0, 100) ?? 0;
  const steps = parseOptionalNumber("steps", flags.steps, 1, 200) ?? 1;
  const seq = parseOptionalNumber("seq", flags.seq, 1, 7);
  const latencyMs = parseOptionalNumber("latency-ms", flags["latency-ms"], 0, 600000);
  const missionId = String(flags.mission || data.activeMissionId || "").trim();
  const url = String(flags.url || "").trim();

  if (!task) fail('log-turn requires --task "<short task name>"');
  if (!goal) fail('log-turn requires --goal "<what the customer tried to do>"');
  if (!VALID_TURN_OUTCOMES.has(outcome)) {
    fail(`Invalid --outcome "${outcome}". Expected: ${[...VALID_TURN_OUTCOMES].join(", ")}`);
  }

  const fAdd = Math.min(wrongTurns * 6, 24);
  if (fAdd > 0) {
    meters.taskFrustration = clamp(meters.taskFrustration + fAdd, 0, 100);
    meters.peakFrustration = Math.max(meters.peakFrustration, meters.taskFrustration);
  }
  const alerts = evaluateAlerts(meters);

  const record = {
    id: `TURN-${String(data.turns.length + 1).padStart(3, "0")}`,
    timestamp: nowIso(),
    missionId,
    url,
    task,
    goal,
    firstGuess: firstGuess || "N/A",
    actualLocation: actualLocation || "N/A",
    wrongTurns,
    steps,
    seq,
    latencyMs,
    outcome,
  };

  data.turns.push(record);
  saveSession(abs, data);

  const notesFile = path.join(path.dirname(abs), "CUSTOMER_NOTES.md");
  const seqStr = seq !== null ? ` · **SEQ:** \`${seq}/7\`` : "";
  fs.appendFileSync(
    notesFile,
    `> **Wayfinding [${record.id}] — ${record.task}:** Outcome \`${record.outcome}\` · **${record.wrongTurns} wrong turn(s)** across ${record.steps} step(s)${seqStr} · First guess: _${record.firstGuess}_ → Found at: _${record.actualLocation}_\n\n`,
    "utf8",
  );

  console.log(
    JSON.stringify(
      {
        status: "turn_recorded",
        id: record.id,
        task,
        wrongTurns,
        seq,
        outcome,
        taskFrustration: meters.taskFrustration,
        frustrationThreshold: meters.frustrationThreshold,
        ...alerts,
      },
      null,
      2,
    ),
  );
}

function cmdLogSafetyBlock(flags) {
  const { abs, data } = loadSession(flags.session);
  if (!Array.isArray(data.safetyEvents)) data.safetyEvents = [];
  const category = String(flags.category || "SAFETY_POLICY_BLOCKED").trim();
  const action = String(flags.action || "").trim();
  const reason = String(flags.reason || "").trim();
  if (!action) fail('log-safety-block requires --action "<blocked action>"');
  if (!reason) fail('log-safety-block requires --reason "<policy reason>"');
  const id = `SAFETY-${String(data.safetyEvents.length + 1).padStart(3, "0")}`;
  const ev = {
    id,
    timestamp: nowIso(),
    missionId: String(flags.mission || data.activeMissionId || "").trim(),
    category,
    action,
    reason,
    url: String(flags.url || "").trim(),
  };
  data.safetyEvents.push(ev);
  saveSession(abs, data);

  const notesFile = path.join(path.dirname(abs), "CUSTOMER_NOTES.md");
  fs.appendFileSync(
    notesFile,
    `> **🛡️ [${ev.id}] HARD SAFETY BLOCK (\`${ev.category}\`) — NOT EXECUTED:** Attempted action \`${ev.action}\` · Reason: ${ev.reason}${ev.url ? ` · URL: ${ev.url}` : ""}\n\n`,
    "utf8",
  );
  console.log(JSON.stringify({ status: "safety_blocked_logged", event: ev }, null, 2));
}

function cmdLogService(flags) {
  const { abs, data } = loadSession(flags.session);
  const service = String(flags.service || "").trim();
  const status = String(flags.status || "").trim();
  const summary = String(flags.summary || "").trim();

  if (!service) fail('log-service requires --service "<service name>"');
  if (!VALID_SERVICE_STATUSES.has(status)) {
    fail(`Invalid --status "${status}". Expected: ${[...VALID_SERVICE_STATUSES].join(", ")}`);
  }
  if (!summary) fail('log-service requires --summary "<1-sentence verdict>"');

  const record = {
    service,
    url: String(flags.url || "").trim(),
    status,
    summary,
    timestamp: nowIso(),
  };

  const existingIdx = data.services.findIndex(
    (s) => s.service.toLowerCase() === service.toLowerCase(),
  );
  if (existingIdx >= 0) data.services[existingIdx] = record;
  else data.services.push(record);

  saveSession(abs, data);
  console.log(JSON.stringify({ status: "service_recorded", service, result: status }, null, 2));
}

function cmdSetScores(flags) {
  const { abs, data } = loadSession(flags.session);
  const wouldBuy = String(flags["would-buy"] || "maybe").trim();
  if (!VALID_WOULD_BUY.has(wouldBuy)) {
    fail(`Invalid --would-buy "${wouldBuy}". Expected: ${[...VALID_WOULD_BUY].join(", ")}`);
  }
  const verdict = String(flags.verdict || "").trim();
  if (!verdict) fail('set-scores requires --verdict "<blunt customer verdict>"');

  const round1 = (v) => (v === null ? null : Math.round(v * 10) / 10);

  let susItems = null;
  let susScore = null;
  let susMethod = "none";

  if (flags["sus-items"]) {
    const computed = computeSusFromItems(flags["sus-items"]);
    susItems = computed.items;
    susScore = computed.score;
    susMethod = "computed-10-item";
  } else if (flags.sus !== undefined && flags.sus !== "") {
    susScore = round1(parseOptionalNumber("sus", flags.sus, 0, 100));
    susMethod = "freehand-estimate";
  }

  const avgSeq = averageSeq(data.turns);

  const independentPlay = round1(parseOptionalNumber("independent-play", flags["independent-play"], 1, 10));
  const funEngagement = round1(parseOptionalNumber("fun-engagement", flags["fun-engagement"], 1, 10));
  const hintHelpfulness = round1(parseOptionalNumber("hint-helpfulness", flags["hint-helpfulness"], 1, 10));
  const touchForgiveness = round1(parseOptionalNumber("touch-forgiveness", flags["touch-forgiveness"], 1, 10));
  const parentalGateSafe = String(flags["parental-gate-safe"] || "").trim().toLowerCase();
  const hasKidMetrics =
    data.touchProfile === "child" ||
    independentPlay !== null ||
    funEngagement !== null ||
    hintHelpfulness !== null ||
    touchForgiveness !== null ||
    Boolean(parentalGateSafe);

  data.scores = {
    clarity: round1(parseOptionalNumber("clarity", flags.clarity, 1, 10)),
    design: round1(parseOptionalNumber("design", flags.design, 1, 10)),
    reliability: round1(parseOptionalNumber("reliability", flags.reliability, 1, 10)),
    completeness: round1(parseOptionalNumber("completeness", flags.completeness, 1, 10)),
    sus: susScore,
    susMethod,
    susItems,
    avgSeq,
    wouldBuy,
    valueVsHassle: String(flags["value-vs-hassle"] || "").trim(),
    verdict,
    kidPlayability: hasKidMetrics
      ? {
          childAge: data.childAge ?? 7,
          minTouchTargetPt: 60,
          independentPlay,
          funEngagement,
          hintHelpfulness,
          touchForgiveness,
          parentalGateSafe: parentalGateSafe || "untested",
        }
      : null,
    recordedAt: nowIso(),
  };

  saveSession(abs, data);
  console.log(JSON.stringify({ status: "scores_recorded", scores: data.scores }, null, 2));
}

function sortBySeverity(items) {
  return [...items].sort((a, b) => {
    const diff = (SEVERITY_RANK[a.severity] ?? 9) - (SEVERITY_RANK[b.severity] ?? 9);
    if (diff !== 0) return diff;
    return a.id.localeCompare(b.id);
  });
}

function renderFindingBlock(item, sessionAbsPath, meters) {
  const lines = [
    `#### ${item.id} · \`${severityBadge(item.severity)}\` · ${item.area}`,
    `- **Observer Summary:** ${item.summary}`,
    `- **Actor Raw Think-Aloud:** "${item.quote}"`,
  ];
  if (item.latentState) lines.push(`- **Actor Latent State:** _${item.latentState}_`);
  if (item.missionId) lines.push(`- **Mission:** \`${item.missionId}\``);
  if (item.location && item.location !== item.area) lines.push(`- **Exact Location:** ${item.location}`);
  if (item.url) lines.push(`- **URL:** ${item.url}`);
  if (item.latencyMs !== null && item.latencyMs !== undefined) {
    lines.push(`- **Measured Latency:** \`${item.latencyMs}ms\``);
  }
  if (item.frustrationAfter !== undefined && item.trustAfter !== undefined) {
    lines.push(
      `- **Meters After Event:** Frustration \`${item.frustrationAfter}/${meters.frustrationThreshold}\` · Trust \`${item.trustAfter}/100\` · Value \`${item.valueAfter ?? "N/A"}/100\``,
    );
  }
  if (item.clicked || item.expectedOutcome || item.gotOutcome) {
    lines.push(`- **Clicked (X):** ${item.clicked || "(not specified)"}`);
    lines.push(`- **Expected (Y):** ${item.expectedOutcome || "(not specified)"}`);
    lines.push(`- **Got Instead (Z):** ${item.gotOutcome || "(not specified)"}`);
  }
  if (item.copyExcerpt) lines.push(`- **Copy / Directions Excerpt:** "${item.copyExcerpt}"`);
  if (item.understood) lines.push(`- **Did Customer Understand?:** \`${item.understood.toUpperCase()}\``);
  if (item.assumed) lines.push(`- **Customer Mental Model (Assumed):** ${item.assumed}`);
  if (item.reality) lines.push(`- **Verified Reality:** ${item.reality}`);
  if (item.missingFeature) {
    const fStat = (item.featureStatus || "missing").toUpperCase();
    lines.push(`- **Feature / Sub-Feature (${fStat}):** ${item.missingFeature}`);
    if (item.whereLooked) lines.push(`- **Where Customer Looked:** ${item.whereLooked}`);
    lines.push(`- **Customer Expectation Tier:** ${gapTierLabel(item.severity)}`);
  }
  if (item.repro) lines.push(`- **Steps to Reproduce:** ${item.repro}`);
  if (item.expected) lines.push(`- **Observer Notes / Suggested Direction:** ${item.expected}`);
  if (item.actual) lines.push(`- **Actual / Telemetry:** ${item.actual}`);
  if (item.screenshot) {
    lines.push(`- **Screenshot:** ${formatScreenshotLink(item.screenshot, sessionAbsPath)}`);
  }
  lines.push("");
  return lines.join("\n");
}

function buildCategorizedFeedbackMarkdown(data, abs, meters, avgSeq, totalWrongTurns) {
  const withCat = (n) => n.feedbackCategory || inferFeedbackCategory(n.type, "");
  const uiNotes = sortBySeverity(
    data.notes.filter((n) => n.type !== "thought" && n.type !== "delight" && withCat(n) === "ui_navigation"),
  );
  const copyNotes = sortBySeverity(
    data.notes.filter((n) => n.type !== "thought" && n.type !== "delight" && withCat(n) === "copywriting"),
  );
  const featureNotes = sortBySeverity(
    data.notes.filter((n) => n.type !== "thought" && n.type !== "delight" && withCat(n) === "features"),
  );
  const workflowNotes = sortBySeverity(
    data.notes.filter(
      (n) =>
        n.type !== "thought" &&
        n.type !== "delight" &&
        (withCat(n) === "workflow" || Boolean(n.clicked || n.expectedOutcome || n.gotOutcome)),
    ),
  );

  const navEaseVerdict = (() => {
    if (avgSeq !== null) {
      if (avgSeq >= 6 && totalWrongTurns === 0) return `Easy (${avgSeq}/7 avg SEQ, 0 wrong turns)`;
      if (avgSeq >= 4.5 && totalWrongTurns <= 2) return `Moderate (${avgSeq}/7 avg SEQ, ${totalWrongTurns} wrong turn(s))`;
      return `Hard / Friction-Heavy (${avgSeq}/7 avg SEQ, ${totalWrongTurns} wrong turn(s))`;
    }
    if (uiNotes.some((n) => n.severity === "blocker" || n.severity === "high")) {
      return `Hard / High-Friction (${uiNotes.length} UI/navigation issue(s))`;
    }
    return uiNotes.length === 0 ? "Easy (0 navigation issues logged)" : `Moderate (${uiNotes.length} UI/navigation issue(s))`;
  })();

  const out = [];
  out.push(`### A. UI & Navigation Feedback — How Easy or Hard Was It to Navigate?`);
  out.push(`- **Overall Navigation Ease Verdict:** **${navEaseVerdict}** · **${uiNotes.length}** UI/navigation finding(s) · **${totalWrongTurns}** wrong turn(s) across **${data.turns.length}** task(s)`);
  out.push("");
  if (uiNotes.length === 0 && data.turns.length === 0) {
    out.push("_No UI or navigation friction logged in this session._");
  } else {
    if (uiNotes.length > 0) {
      out.push("| ID | Severity | Page / Location | Navigation Issue | Customer Quote |");
      out.push("|---|---|---|---|---|");
      for (const n of uiNotes) {
        const loc = n.url ? `${n.location || n.area} (${n.url})` : (n.location || n.area);
        out.push(`| \`${n.id}\` | **${severityBadge(n.severity)}** | ${escapeTable(loc)} | ${escapeTable(n.summary)} | "${escapeTable(n.quote)}" |`);
      }
      out.push("");
    }
    if (data.turns.length > 0) {
      out.push("| Task | First Visual Guess | Actual Location | Wrong Turns | SEQ (1–7) | Outcome |");
      out.push("|---|---|---|---:|---:|---|");
      for (const t of data.turns) {
        out.push(`| ${escapeTable(t.task)} | ${escapeTable(t.firstGuess)} | ${escapeTable(t.actualLocation)} | ${t.wrongTurns} | ${t.seq ?? "—"} | \`${t.outcome}\` |`);
      }
      out.push("");
    }
  }

  out.push(`### B. Copywriting & Directions Feedback — Did They Understand What Was Written?`);
  out.push(`- **Total Copywriting / Comprehension Findings:** **${copyNotes.length}**`);
  out.push("");
  if (copyNotes.length === 0) {
    out.push("_Customer understood all visible headings, labels, and directions — no copywriting confusion logged._");
    out.push("");
  } else {
    out.push("| ID | Severity | Page / Location | Understood? | Confusing Copy / Directions | Customer Reaction & Diagnosis |");
    out.push("|---|---|---|---|---|---|");
    for (const n of copyNotes) {
      const loc = n.url ? `${n.location || n.area} (${n.url})` : (n.location || n.area);
      const und = n.understood ? `\`${n.understood.toUpperCase()}\`` : "`NO`";
      const excerpt = n.copyExcerpt ? `"${n.copyExcerpt}"` : n.area;
      out.push(`| \`${n.id}\` | **${severityBadge(n.severity)}** | ${escapeTable(loc)} | ${und} | ${escapeTable(excerpt)} | "${escapeTable(n.quote)}" — ${escapeTable(n.summary)} |`);
    }
    out.push("");
  }

  out.push(`### C. Feature & Sub-Feature Feedback — What Was Missing or Couldn't Be Found?`);
  out.push(`- **Total Missing / Unfound Capabilities & Workarounds:** **${featureNotes.length}**`);
  out.push("");
  if (featureNotes.length === 0) {
    out.push("_No missing or unfound features surfaced organically during this session._");
    out.push("");
  } else {
    out.push("| ID | Status | Severity | Feature / Sub-Feature | Where Customer Looked | Customer Quote & Workaround |");
    out.push("|---|---|---|---|---|---|");
    for (const n of featureNotes) {
      const status = n.featureStatus
        ? n.featureStatus.toUpperCase()
        : n.type === "workaround"
          ? "UNFOUND / WORKAROUND"
          : "MISSING";
      const cap = n.missingFeature || n.summary;
      const looked = n.whereLooked || (n.url ? `${n.location || n.area} (${n.url})` : (n.location || n.area));
      out.push(`| \`${n.id}\` | \`${status}\` | **${severityBadge(n.severity)}** | ${escapeTable(cap)} | ${escapeTable(looked)} | "${escapeTable(n.quote)}" |`);
    }
    out.push("");
  }

  out.push(`### D. Workflow & Expectation Feedback — Clicked X, Expected Y, Got Z`);
  out.push(`- **Total Expectation Mismatches / Broken Workflows:** **${workflowNotes.length}**`);
  out.push("");
  if (workflowNotes.length === 0) {
    out.push("_No workflow expectation mismatches logged in this session._");
    out.push("");
  } else {
    out.push("| ID | Severity | Where It Happened (Location / URL) | Clicked (X) | Expected (Y) | Got Instead (Z) | Customer Quote |");
    out.push("|---|---|---|---|---|---|---|");
    for (const n of workflowNotes) {
      const loc = n.url ? `${n.location || n.area} (${n.url})` : (n.location || n.area);
      const x = n.clicked || n.repro || n.area;
      const y = n.expectedOutcome || n.assumed || n.expected || "—";
      const z = n.gotOutcome || n.reality || n.actual || n.summary;
      out.push(`| \`${n.id}\` | **${severityBadge(n.severity)}** | ${escapeTable(loc)} | ${escapeTable(x)} | ${escapeTable(y)} | ${escapeTable(z)} | "${escapeTable(n.quote)}" |`);
    }
    out.push("");
  }

  return {
    markdown: out.join("\n"),
    counts: {
      ui_navigation: uiNotes.length,
      copywriting: copyNotes.length,
      features: featureNotes.length,
      workflow: workflowNotes.length,
    },
  };
}

function cmdRenderReport(flags) {
  const { abs, data } = loadSession(flags.session);
  const meters = ensureState(data);
  const outPath = flags.out
    ? path.resolve(String(flags.out))
    : path.join(path.dirname(abs), "CUSTOMER_SIMULATION_REPORT.md");

  const churns = sortBySeverity(data.notes.filter((n) => n.type === "churn_point"));
  const bugs = sortBySeverity(data.notes.filter((n) => n.type === "bug"));
  const confusions = sortBySeverity(data.notes.filter((n) => n.type === "confusion"));
  const wordings = sortBySeverity(data.notes.filter((n) => n.type === "wording"));
  const designs = sortBySeverity(data.notes.filter((n) => n.type === "design"));
  const workarounds = sortBySeverity(data.notes.filter((n) => n.type === "workaround"));
  const mentalModels = sortBySeverity(data.notes.filter((n) => n.type === "mental_model"));
  const workflowMismatches = sortBySeverity(data.notes.filter((n) => n.type === "workflow_mismatch"));
  const gaps = sortBySeverity(data.notes.filter((n) => n.type === "missing_feature"));
  const delights = data.notes.filter((n) => n.type === "delight");
  const totalWrongTurns = data.turns.reduce((acc, t) => acc + (t.wrongTurns || 0), 0);
  const avgSeq = averageSeq(data.turns);
  const categorized = buildCategorizedFeedbackMarkdown(data, abs, meters, avgSeq, totalWrongTurns);

  const topPriority = sortBySeverity(
    data.notes.filter(
      (n) =>
        n.type !== "thought" &&
        n.type !== "delight" &&
        n.type !== "missing_feature" &&
        (n.severity === "blocker" || n.severity === "high"),
    ),
  );

  const dateLabel = (data.startedAt || nowIso()).slice(0, 10);
  const md = [];

  md.push(`# Customer Simulation Report v3.1 — \`${data.preset}\` (${dateLabel})`);
  md.push("");
  md.push("## 1. Session Overview & Behavioral Economics");
  md.push(`- **Target URL:** ${data.targetUrl}${data.variantLabel ? ` · **Variant:** \`${data.variantLabel}\`` : ""}`);
  md.push(`- **Preset & Viewport:** \`${data.preset}\` · \`${data.viewport || "1440x900"}\``);
  md.push(`- **Simulated Customer Persona:** ${data.persona}`);
  md.push(`- **Browser Driver & Isolation:** \`${data.driver}\` · \`${data.actorIsolation || "isolated-subagent"}\``);
  if (data.grounding) md.push(`- **Real-User Grounding:** ${data.grounding}`);
  if (data.personaCardFile && fs.existsSync(data.personaCardFile)) {
    md.push(`- **Persona Memory Card:** [PERSONA_MEMORY.md](${toFileUrl(data.personaCardFile)})`);
  }
  md.push(`- **Active Modules:** ${(data.modules || []).map((m) => `\`${m}\``).join(", ")}`);
  md.push(
    `- **Task Frustration:** \`0\` → **\`${meters.taskFrustration}/${meters.frustrationThreshold}\`** _(Peak: \`${meters.peakFrustration}/100\` · Abandon Threshold: \`>= ${meters.frustrationThreshold}\`)_`,
  );
  md.push(
    `- **Cumulative Trust:** \`${meters.initialTrust}\` → **\`${meters.trust}/100\`** _(Lowest: \`${meters.minTrust}/100\` · Churn Threshold: \`<= ${meters.trustChurnThreshold}\`)_`,
  );
  md.push(
    `- **Perceived Value:** \`${meters.initialValue}\` → **\`${meters.perceivedValue}/100\`** _(Range: \`${meters.minValue}–${meters.maxValue}\`)_`,
  );
  md.push(
    `- **Wayfinding & Task Ease:** **${totalWrongTurns}** wrong turn(s) across **${data.turns.length}** task(s)${avgSeq !== null ? ` · Average Post-Task SEQ: **\`${avgSeq} / 7\`**` : ""}`,
  );
  md.push(
    `- **Findings Totals:** **${churns.length}** Churn Points · **${bugs.length}** Bugs · **${confusions.length}** Confusing Flows · **${wordings.length}** Wording Issues · **${designs.length}** Design Flaws · **${workarounds.length}** Workarounds · **${mentalModels.length}** Mental-Model Probes · **${gaps.length}** Missing Capabilities · **${delights.length}** Delights`,
  );
  md.push("");

  md.push("## 2. Executive Scorecard & Blunt Customer Verdict");
  if (data.scores) {
    const buyMap = {
      yes: "Yes — Ready to Pay",
      maybe: "Maybe — Hesitant Until Friction Is Fixed",
      "not-yet": "Not Yet — Too Much Friction / Weak Value Proof",
    };
    md.push("| Dimension | Customer Rating |");
    md.push("|---|---|");
    md.push(`| Clarity & Ease of Use | ${data.scores.clarity ?? "N/A"} / 10 |`);
    md.push(`| Design & Visual Polish | ${data.scores.design ?? "N/A"} / 10 |`);
    md.push(`| Reliability & Bug-Free Feel | ${data.scores.reliability ?? "N/A"} / 10 |`);
    md.push(`| Feature Completeness | ${data.scores.completeness ?? "N/A"} / 10 |`);
    md.push(
      `| **Average Post-Task SEQ (1–7)** | **${avgSeq !== null ? `${avgSeq} / 7` : "N/A"}** |`,
    );
    if (data.scores.kidPlayability) {
      const kp = data.scores.kidPlayability;
      md.push(`| **Kid Independent Play (No Adult Help, Age ${kp.childAge})** | **${kp.independentPlay ?? "N/A"} / 10** |`);
      md.push(`| **Fun & Engagement Loop** | **${kp.funEngagement ?? "N/A"} / 10** |`);
      md.push(`| **Wrong-Answer Hint Helpfulness** | **${kp.hintHelpfulness ?? "N/A"} / 10** |`);
      md.push(`| **Touch Forgiveness (60pt Kid Floor)** | **${kp.touchForgiveness ?? "N/A"} / 10** |`);
      md.push(`| **Parental Gate / COPPA Containment** | **\`${String(kp.parentalGateSafe || "untested").toUpperCase()}\`** |`);
    } else {
      md.push(
        `| **System Usability Scale (SUS)** | **${data.scores.sus !== null && data.scores.sus !== undefined ? `${data.scores.sus} / 100 (${susBand(data.scores.sus)})` : "N/A"}** _(${data.scores.susMethod || "n/a"})_ |`,
      );
      md.push(
        `| **Would This Customer Switch/Pay Today?** | **${buyMap[data.scores.wouldBuy] || data.scores.wouldBuy}** |`,
      );
    }
    md.push("");
    if (data.scores.valueVsHassle) {
      md.push(`- **Value vs. Hassle Trade-Off:** "${data.scores.valueVsHassle}"`);
    }
    md.push(`> **Customer Bottom Line:** "${data.scores.verdict}"`);
    md.push("");
    if (Array.isArray(data.scores.susItems) && data.scores.susItems.length === 10) {
      md.push("<details><summary>Computed 10-Item SUS Breakdown</summary>\n");
      md.push("| # | SUS Statement | Rating (1–5) |");
      md.push("|---:|---|---:|");
      for (let i = 0; i < 10; i += 1) {
        md.push(`| ${i + 1} | ${SUS_ITEMS[i]} | ${data.scores.susItems[i]} |`);
      }
      md.push("\n</details>\n");
    }
    md.push(
      "_Epistemic Note: Synthetic customer runs excel at finding flow friction, broken states, jargon, mental-model traps, and early hypotheses; validate pricing, positioning, and final product bets with real human customers._",
    );
  } else {
    md.push("_No overall scores recorded yet. Run `set-scores` to populate this scorecard._");
  }
  md.push("");

  const safetyEvents = Array.isArray(data.safetyEvents) ? data.safetyEvents : [];
  const sp = data.safetyPolicy || {
    allowEmail: false,
    approvedEmails: [],
    allowPayments: false,
    allowDelete: false,
    allowCodeModification: false,
    allowOutboundComms: false,
    allowPublicPublish: false,
    allowAccountSecurityMutations: false,
    allowLegalFinancialCommitments: false,
    allowedHosts: [],
  };
  const emailPolicyLabel =
    sp.allowEmail && Array.isArray(sp.approvedEmails) && sp.approvedEmails.length > 0
      ? `ALLOWLIST ONLY (${sp.approvedEmails.join(", ")})`
      : "BLOCKED (default fail-closed)";
  const safetyMd = [
    `## Safety Guardrails & Compliance Audit`,
    `- **Emails:** \`${emailPolicyLabel}\` · **Payments:** \`BLOCKED\` · **Deletions:** \`BLOCKED\` · **Code Modifications:** \`BLOCKED\``,
    `- **SMS/Social/Webhooks:** \`BLOCKED\` · **Public Publishing:** \`BLOCKED\` · **Account/Security/API Keys:** \`BLOCKED\` · **Legal/Refunds/E-Sign:** \`BLOCKED\``,
    `- **Allowed Host Scope:** ${Array.isArray(sp.allowedHosts) && sp.allowedHosts.length ? sp.allowedHosts.map((h) => `\`${h}\``).join(", ") : "_Target origin only_"}`,
    `- **Intercepted Unsafe Actions (Prevented Before Execution):** **${safetyEvents.length}**`,
    "",
  ];
  if (safetyEvents.length > 0) {
    safetyMd.push("| ID | Policy Category | Intercepted Action (NOT Executed) | Reason | URL |");
    safetyMd.push("|---|---|---|---|---|");
    for (const ev of safetyEvents) {
      safetyMd.push(
        `| \`${ev.id}\` | \`${ev.category}\` | ${escapeTable(ev.action)} | ${escapeTable(ev.reason)} | ${escapeTable(ev.url || "—")} |`,
      );
    }
    safetyMd.push("");
  }

  md.push("## 2B. Structured Customer Feedback by Category (A · UI / B · Copywriting / C · Features / D · Workflow X→Y→Z)");
  md.push("");
  md.push(categorized.markdown);
  md.push(safetyMd.join("\n"));

  md.push("## 3. Abandonment & Churn Points — Where a Real Customer Walks Away");
  if (churns.length === 0) {
    md.push(
      meters.totalAbandonAlerts > 0
        ? "_A frustration or trust threshold was crossed during this session, though no explicit `churn_point` note was logged — review blockers below._"
        : "_No task-abandonment or trust-churn threshold crossed during this session._",
    );
    md.push("");
  } else {
    for (const ch of churns) md.push(renderFindingBlock(ch, abs, meters));
  }

  md.push("## 4. Fix This First — Blockers & High-Severity Issues");
  if (topPriority.length === 0) {
    md.push("_No blocker or high-severity defects recorded in this session._");
  } else {
    md.push("| ID | Type | Severity | Area | Observer Summary |");
    md.push("|---|---|---|---|---|");
    for (const item of topPriority) {
      md.push(
        `| \`${item.id}\` | \`${item.type}\` | **${severityBadge(item.severity)}** | ${escapeTable(item.area)} | ${escapeTable(item.summary)} |`,
      );
    }
  }
  md.push("");

  md.push("## 5. Task Wayfinding, Wrong Turns & Post-Task SEQ");
  if (data.turns.length === 0) {
    md.push("_No discrete task turns logged via `log-turn`._");
  } else {
    md.push("| ID | Task | First Gut Guess | Actual Location | Wrong Turns | Steps | SEQ (1–7) | Outcome |");
    md.push("|---|---|---|---|---:|---:|---:|---|");
    for (const t of data.turns) {
      md.push(
        `| \`${t.id}\` | ${escapeTable(t.task)} | ${escapeTable(t.firstGuess)} | ${escapeTable(t.actualLocation)} | ${t.wrongTurns} | ${t.steps} | ${t.seq ?? "—"} | \`${t.outcome}\` |`,
      );
    }
  }
  md.push("");

  md.push("## 6. Mental-Model Probes & Improvised Human Workarounds");
  md.push("### 6A. Mental-Model Comprehension Checks (`MODEL`)");
  if (mentalModels.length === 0) md.push("_No comprehension probes logged._\n");
  else for (const m of mentalModels) md.push(renderFindingBlock(m, abs, meters));
  md.push("### 6B. Improvised Human Workarounds (`HACK`)");
  if (workarounds.length === 0) md.push("_No workarounds improvised during this session._\n");
  else for (const w of workarounds) md.push(renderFindingBlock(w, abs, meters));

  md.push("## 7. Service & Mission Coverage Scorecard");
  if (data.services.length === 0) {
    md.push("_No services logged via `log-service` yet._");
  } else {
    md.push("| Service / Stage | Status | Customer Experience Summary | URL |");
    md.push("|---|---|---|---|");
    for (const s of data.services) {
      md.push(
        `| ${escapeTable(s.service)} | \`${s.status}\` | ${escapeTable(s.summary)} | ${escapeTable(s.url)} |`,
      );
    }
  }
  md.push("");

  md.push("## 8. Bug Register (Things Plain Old Broken)");
  if (bugs.length === 0) md.push("_No functional bugs encountered during this session._\n");
  else for (const b of bugs) md.push(renderFindingBlock(b, abs, meters));

  md.push("## 9. Confusion, Poor Wording & Design Flaws");
  md.push("");
  md.push("### 9A. Confusing Flows & Wayfinding (`UX`)");
  if (confusions.length === 0) md.push("_No flow or wayfinding confusion logged._\n");
  else for (const c of confusions) md.push(renderFindingBlock(c, abs, meters));

  md.push("### 9B. Poor Wording, Jargon & Unclear Copy (`COPY`)");
  if (wordings.length === 0) md.push("_No wording or jargon issues logged._\n");
  else for (const w of wordings) md.push(renderFindingBlock(w, abs, meters));

  md.push("### 9C. Design, Layout & Visual Polish Flaws (`UI`)");
  if (designs.length === 0) md.push("_No visual or design flaws logged._\n");
  else for (const d of designs) md.push(renderFindingBlock(d, abs, meters));

  md.push("## 10. Unmet Customer Expectations — Missing Capabilities (`GAP`)");
  if (gaps.length === 0) {
    md.push("_No missing capabilities surfaced naturally during this session._\n");
  } else {
    md.push("| ID | Expectation Tier | Area | Raw Customer Reaction | Missing Capability |");
    md.push("|---|---|---|---|---|");
    for (const g of gaps) {
      md.push(
        `| \`${g.id}\` | ${escapeTable(gapTierLabel(g.severity))} | ${escapeTable(g.area)} | "${escapeTable(g.quote)}" | ${escapeTable(g.missingFeature)} |`,
      );
    }
    md.push("");
    for (const g of gaps) md.push(renderFindingBlock(g, abs, meters));
  }

  md.push("## 11. What Worked Well (Value Drivers & Delights to Preserve)");
  if (delights.length === 0) md.push("_No delight notes logged._\n");
  else {
    for (const w of delights) {
      md.push(`- **${w.id} (${w.area}):** "${w.quote}" — ${w.summary}`);
    }
    md.push("");
  }

  md.push("## 12. Chronological Actor Diary & Observer Log");
  if (data.notes.length === 0) md.push("_No notes recorded yet._\n");
  else {
    for (const n of data.notes) {
      const shot = n.screenshot ? ` · Screenshot: ${formatScreenshotLink(n.screenshot, abs)}` : "";
      const meterInfo =
        n.frustrationAfter !== undefined
          ? ` [F:${n.frustrationAfter}/${meters.frustrationThreshold} T:${n.trustAfter} V:${n.valueAfter ?? "-"}]`
          : "";
      md.push(
        `- **\`${n.id}\`** _(${n.area}, \`${n.type}/${n.severity}\`${meterInfo})_: "${n.quote}" — ${n.summary}${shot}`,
      );
    }
    md.push("");
  }

  const fmtIds = (arr) => (arr.length ? arr.map((x) => `\`${x.id}\``).join(", ") : "_None_");
  md.push("## 13. Phase 4 `/plan` Handoff Manifest");
  md.push(
    "Ready for `modules/plan-handoff.md` (unblindfold codebase mapping + mental-model diff → approval-gated `implementation_plan.md`):",
  );
  md.push(
    `- **Track 1 — Copy, Jargon & Mental-Model Clarity:** ${fmtIds([...wordings, ...mentalModels, ...confusions.filter((c) => c.severity !== "blocker")])}`,
  );
  md.push(
    `- **Track 2 — Churn-Point, Bug, Workflow-Mismatch & Workaround Fixes:** ${fmtIds([...churns, ...bugs, ...workflowMismatches, ...workarounds, ...confusions.filter((c) => c.severity === "blocker")])}`,
  );
  md.push(`- **Track 3 — Visual, Design & Responsive Polish:** ${fmtIds(designs)}`);
  md.push(`- **Track 4 — Missing Capabilities (\`GAP\` Roadmap):** ${fmtIds(gaps)}`);
  md.push("");

  fs.writeFileSync(outPath, `${md.join("\n")}\n`, "utf8");

  // Also emit standalone FEEDBACK_BY_CATEGORY.md right next to the main report for direct sharing!
  const categoryOutPath = path.join(path.dirname(outPath), "FEEDBACK_BY_CATEGORY.md");
  const catDoc = [
    `# Customer Feedback by Category — \`${data.preset}\` (${dateLabel})`,
    "",
    `- **Target URL:** ${data.targetUrl}`,
    `- **Simulated Persona:** ${data.persona} · **Viewport:** \`${data.viewport || "1440x900"}\``,
    `- **Full Report:** [CUSTOMER_SIMULATION_REPORT.md](${toFileUrl(outPath)})`,
    "",
    safetyMd.join("\n"),
    categorized.markdown,
  ].join("\n");
  fs.writeFileSync(categoryOutPath, `${catDoc}\n`, "utf8");

  console.log(
    JSON.stringify(
      {
        status: "rendered",
        reportPath: outPath,
        categoryReportPath: categoryOutPath,
        categoryCounts: categorized.counts,
        meters: {
          taskFrustration: meters.taskFrustration,
          peakFrustration: meters.peakFrustration,
          frustrationThreshold: meters.frustrationThreshold,
          trust: meters.trust,
          minTrust: meters.minTrust,
          perceivedValue: meters.perceivedValue,
          totalAbandonAlerts: meters.totalAbandonAlerts,
        },
        avgSeq,
        totals: {
          churn_point: churns.length,
          bugs: bugs.length,
          confusion: confusions.length,
          wording: wordings.length,
          design: designs.length,
          workaround: workarounds.length,
          mental_model: mentalModels.length,
          missing_feature: gaps.length,
          delight: delights.length,
          wrongTurns: totalWrongTurns,
          services: data.services.length,
          totalNotes: data.notes.length,
        },
      },
      null,
      2,
    ),
  );
}

function cmdMergePanel(flags) {
  const rawList = String(flags.sessions || "").trim();
  if (!rawList) fail("merge-panel requires --sessions <a.json,b.json,...>");
  const paths = rawList
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (paths.length < 2) fail("merge-panel requires at least 2 session files");

  const loaded = paths.map((p) => loadSession(p));
  const outPath = flags.out
    ? path.resolve(String(flags.out))
    : path.join(path.dirname(loaded[0].abs), "..", "PANEL_SIMULATION_REPORT.md");

  fs.mkdirSync(path.dirname(outPath), { recursive: true });

  const areaMap = new Map();
  for (const { data } of loaded) {
    const persona = data.persona;
    for (const n of data.notes) {
      if (n.type === "thought" || n.type === "delight") continue;
      const norm = normalizeRouteKey(n.url, n.area);
      if (!areaMap.has(norm.key)) {
        areaMap.set(norm.key, {
          key: norm.key,
          labels: new Set(),
          personas: new Set(),
          items: [],
        });
      }
      const bucket = areaMap.get(norm.key);
      bucket.labels.add(n.area || norm.label);
      bucket.personas.add(persona);
      bucket.items.push({ persona, ...n });
    }
  }

  const hotspots = [...areaMap.values()].sort((a, b) => {
    if (b.personas.size !== a.personas.size) return b.personas.size - a.personas.size;
    return b.items.length - a.items.length;
  });

  const md = [];
  md.push(`# Multi-Persona Customer Panel Report v3.1 (${nowIso().slice(0, 10)})`);
  md.push("");
  md.push(
    `Merged **${loaded.length}** independently isolated blindfolded customer sessions to expose cross-persona convergence hotspots (matched by normalized route & canonical area).`,
  );
  md.push("");

  md.push("## 1. Cross-Persona Scorecard Comparison");
  md.push(
    "| Panelist Persona | Viewport | Peak Frust. | Final Trust | Value | Churns | Workarounds | Wrong Turns | Avg SEQ | SUS (/100) | Would Pay |",
  );
  md.push("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|");
  for (const { data } of loaded) {
    const m = ensureState(data);
    const churnCount = data.notes.filter((n) => n.type === "churn_point").length;
    const hackCount = data.notes.filter((n) => n.type === "workaround").length;
    const wrongTurns = data.turns.reduce((a, t) => a + (t.wrongTurns || 0), 0);
    const seq = averageSeq(data.turns);
    const susVal =
      data.scores?.sus !== null && data.scores?.sus !== undefined
        ? `${data.scores.sus} (${susBand(data.scores.sus)})`
        : "N/A";
    md.push(
      `| ${escapeTable(data.persona)} | \`${data.viewport || "1440x900"}\` | ${m.peakFrustration}/${m.frustrationThreshold} | ${m.trust}/100 | ${m.perceivedValue}/100 | ${churnCount} | ${hackCount} | ${wrongTurns} | ${seq ?? "—"} | ${escapeTable(susVal)} | \`${data.scores?.wouldBuy || "N/A"}\` |`,
    );
  }
  md.push("");

  md.push("## 2. Multi-Persona Convergence Hotspots (Fix These First!)");
  const multiHits = hotspots.filter((h) => h.personas.size >= 2);
  if (multiHits.length === 0) {
    md.push("_No surface hit friction across 2+ isolated panelists — review individual persona reports below._");
  } else {
    md.push("| Normalized Surface | Area Labels | Panelists Tripped | Total Findings | Representative Issues |");
    md.push("|---|---|---:|---:|---|");
    for (const h of multiHits) {
      const sample = h.items
        .slice(0, 3)
        .map((x) => `${x.id} (${x.type}): ${x.summary}`)
        .join("; ");
      md.push(
        `| **\`${escapeTable(h.key)}\`** | ${escapeTable([...h.labels].join(" / "))} | **${h.personas.size} / ${loaded.length}** | ${h.items.length} | ${escapeTable(sample)} |`,
      );
    }
  }
  md.push("");

  md.push("## 3. Combined Blockers, Bugs, Workarounds & Mental-Model Traps");
  const allSevere = [];
  for (const { data } of loaded) {
    for (const n of data.notes) {
      if (["bug", "churn_point", "workaround", "mental_model"].includes(n.type)) {
        allSevere.push({ persona: data.persona, ...n });
      }
    }
  }
  if (allSevere.length === 0) {
    md.push("_No bugs, churn points, workarounds, or mental-model mismatches recorded._");
  } else {
    md.push("| Panelist | ID | Type | Severity | Area | Summary |");
    md.push("|---|---|---|---|---|---|");
    for (const item of sortBySeverity(allSevere)) {
      md.push(
        `| ${escapeTable(item.persona)} | \`${item.id}\` | \`${item.type}\` | **${severityBadge(item.severity)}** | ${escapeTable(item.area)} | ${escapeTable(item.summary)} |`,
      );
    }
  }
  md.push("");

  md.push("## 4. Combined Unmet Expectations (`GAP`)");
  const allGaps = [];
  for (const { data } of loaded) {
    for (const n of data.notes) {
      if (n.type === "missing_feature") allGaps.push({ persona: data.persona, ...n });
    }
  }
  if (allGaps.length === 0) {
    md.push("_No missing capabilities recorded across panelists._");
  } else {
    md.push("| Panelist | ID | Tier | Area | Raw Customer Reaction | Missing Capability |");
    md.push("|---|---|---|---|---|---|");
    for (const g of sortBySeverity(allGaps)) {
      md.push(
        `| ${escapeTable(g.persona)} | \`${g.id}\` | ${escapeTable(gapTierLabel(g.severity))} | ${escapeTable(g.area)} | "${escapeTable(g.quote)}" | ${escapeTable(g.missingFeature)} |`,
      );
    }
  }
  md.push("");

  md.push("## 5. Individual Panelist Reports");
  for (const { abs, data } of loaded) {
    const individualReport = path.join(path.dirname(abs), "CUSTOMER_SIMULATION_REPORT.md");
    md.push(
      `- **${data.persona}** — [session.json](${toFileUrl(abs)})${fs.existsSync(individualReport) ? ` · [CUSTOMER_SIMULATION_REPORT.md](${toFileUrl(individualReport)})` : ""}`,
    );
  }
  md.push("");

  fs.writeFileSync(outPath, `${md.join("\n")}\n`, "utf8");
  console.log(
    JSON.stringify(
      {
        status: "panel_merged",
        outPath,
        panelists: loaded.length,
        convergenceHotspots: multiHits.length,
        totalSevere: allSevere.length,
        totalGaps: allGaps.length,
      },
      null,
      2,
    ),
  );
}

function summarizeRunMetrics(data) {
  const m = ensureState(data);
  const notes = data.notes || [];
  const frictionNotes = notes.filter((n) => n.type !== "thought" && n.type !== "delight");
  const surfaces = new Map();
  for (const n of frictionNotes) {
    const norm = normalizeRouteKey(n.url, n.area);
    if (!surfaces.has(norm.key)) surfaces.set(norm.key, []);
    surfaces.get(norm.key).push(n);
  }
  return {
    sus: data.scores?.sus ?? null,
    avgSeq: averageSeq(data.turns),
    wrongTurns: (data.turns || []).reduce((acc, t) => acc + (t.wrongTurns || 0), 0),
    peakFrustration: m.peakFrustration,
    trust: m.trust,
    value: m.perceivedValue,
    churns: notes.filter((n) => n.type === "churn_point").length,
    blockersAndHigh: frictionNotes.filter(
      (n) => n.severity === "blocker" || n.severity === "high",
    ).length,
    bugs: notes.filter((n) => n.type === "bug").length,
    workarounds: notes.filter((n) => n.type === "workaround").length,
    mentalModels: notes.filter((n) => n.type === "mental_model").length,
    delights: notes.filter((n) => n.type === "delight").length,
    wouldBuy: data.scores?.wouldBuy || "N/A",
    surfaces,
  };
}

function fmtSignedDelta(a, b, unit = "") {
  if (a === null || a === undefined || b === null || b === undefined) return "N/A";
  const d = Math.round((b - a) * 100) / 100;
  return `${d > 0 ? `+${d}` : d}${unit}`;
}

function cmdCompareRuns(flags) {
  if (!flags.baseline) fail("compare-runs requires --baseline <sessionA.json>");
  if (!flags.candidate) fail("compare-runs requires --candidate <sessionB.json>");

  const base = loadSession(flags.baseline);
  const cand = loadSession(flags.candidate);
  const labelA = String(flags["label-a"] || base.data.variantLabel || "Variant A (Baseline)").trim();
  const labelB = String(flags["label-b"] || cand.data.variantLabel || "Variant B (Candidate)").trim();
  const outPath = flags.out
    ? path.resolve(String(flags.out))
    : path.join(path.dirname(cand.abs), "AB_COMPARISON_REPORT.md");

  fs.mkdirSync(path.dirname(outPath), { recursive: true });

  const a = summarizeRunMetrics(base.data);
  const b = summarizeRunMetrics(cand.data);

  // Score signals for objective winner classification (Agent A/B pattern)
  let candidatePoints = 0;
  let baselinePoints = 0;
  if (a.sus !== null && b.sus !== null) {
    if (b.sus - a.sus >= 5) candidatePoints += 2;
    else if (a.sus - b.sus >= 5) baselinePoints += 2;
  }
  if (a.avgSeq !== null && b.avgSeq !== null) {
    if (b.avgSeq - a.avgSeq >= 0.5) candidatePoints += 2;
    else if (a.avgSeq - b.avgSeq >= 0.5) baselinePoints += 2;
  }
  if (b.blockersAndHigh < a.blockersAndHigh) candidatePoints += 2;
  else if (b.blockersAndHigh > a.blockersAndHigh) baselinePoints += 2;
  if (b.wrongTurns < a.wrongTurns) candidatePoints += 1;
  else if (b.wrongTurns > a.wrongTurns) baselinePoints += 1;
  if (b.workarounds < a.workarounds) candidatePoints += 1;
  else if (b.workarounds > a.workarounds) baselinePoints += 1;
  if (b.peakFrustration + 10 <= a.peakFrustration) candidatePoints += 1;
  else if (a.peakFrustration + 10 <= b.peakFrustration) baselinePoints += 1;

  let verdict = "inconclusive";
  if (candidatePoints >= baselinePoints + 2) verdict = "candidate-wins";
  else if (baselinePoints >= candidatePoints + 2) verdict = "baseline-wins";
  else if (candidatePoints > 0 && baselinePoints > 0) verdict = "mixed-tradeoff";

  const resolvedSurfaces = [];
  const persistedSurfaces = [];
  const regressedSurfaces = [];
  const allKeys = new Set([...a.surfaces.keys(), ...b.surfaces.keys()]);
  for (const key of [...allKeys].sort()) {
    const inA = a.surfaces.get(key) || [];
    const inB = b.surfaces.get(key) || [];
    if (inA.length > 0 && inB.length === 0) {
      resolvedSurfaces.push({ key, countA: inA.length, sample: inA[0].summary });
    } else if (inA.length === 0 && inB.length > 0) {
      regressedSurfaces.push({ key, countB: inB.length, sample: inB[0].summary });
    } else if (inA.length > 0 && inB.length > 0) {
      persistedSurfaces.push({
        key,
        countA: inA.length,
        countB: inB.length,
        sampleB: inB[0].summary,
      });
    }
  }

  const md = [];
  md.push(`# Blinded A/B Customer Comparison Report v3.1 (${nowIso().slice(0, 10)})`);
  md.push("");
  md.push(`- **${labelA}:** ${base.data.targetUrl} · Persona: _${base.data.persona}_ · [session.json](${toFileUrl(base.abs)})`);
  md.push(`- **${labelB}:** ${cand.data.targetUrl} · Persona: _${cand.data.persona}_ · [session.json](${toFileUrl(cand.abs)})`);
  md.push(`- **Objective Comparison Verdict:** **\`${verdict}\`** _(Candidate signal score: ${candidatePoints} · Baseline signal score: ${baselinePoints})_`);
  md.push("");

  md.push("## 1. Quantitative Delta Scorecard");
  md.push(`| Metric | ${escapeTable(labelA)} | ${escapeTable(labelB)} | Delta (B − A) |`);
  md.push("|---|---:|---:|---:|");
  md.push(`| **Computed SUS (0–100)** | ${a.sus ?? "N/A"} | ${b.sus ?? "N/A"} | **${fmtSignedDelta(a.sus, b.sus)}** |`);
  md.push(`| **Average Post-Task SEQ (1–7)** | ${a.avgSeq ?? "N/A"} | ${b.avgSeq ?? "N/A"} | **${fmtSignedDelta(a.avgSeq, b.avgSeq)}** |`);
  md.push(`| **Wrong Turns** _(lower is better)_ | ${a.wrongTurns} | ${b.wrongTurns} | ${fmtSignedDelta(a.wrongTurns, b.wrongTurns)} |`);
  md.push(`| **Peak Task Frustration** _(lower is better)_ | ${a.peakFrustration} | ${b.peakFrustration} | ${fmtSignedDelta(a.peakFrustration, b.peakFrustration)} |`);
  md.push(`| **Final Trust (0–100)** | ${a.trust} | ${b.trust} | ${fmtSignedDelta(a.trust, b.trust)} |`);
  md.push(`| **Perceived Value (0–100)** | ${a.value} | ${b.value} | ${fmtSignedDelta(a.value, b.value)} |`);
  md.push(`| **Churn Points** | ${a.churns} | ${b.churns} | ${fmtSignedDelta(a.churns, b.churns)} |`);
  md.push(`| **Blocker + High Issues** | ${a.blockersAndHigh} | ${b.blockersAndHigh} | ${fmtSignedDelta(a.blockersAndHigh, b.blockersAndHigh)} |`);
  md.push(`| **Bugs (\`BUG\`)** | ${a.bugs} | ${b.bugs} | ${fmtSignedDelta(a.bugs, b.bugs)} |`);
  md.push(`| **Forced Workarounds (\`HACK\`)** | ${a.workarounds} | ${b.workarounds} | ${fmtSignedDelta(a.workarounds, b.workarounds)} |`);
  md.push(`| **Mental-Model Probes (\`MODEL\`)** | ${a.mentalModels} | ${b.mentalModels} | ${fmtSignedDelta(a.mentalModels, b.mentalModels)} |`);
  md.push(`| **Would Switch / Pay** | \`${a.wouldBuy}\` | \`${b.wouldBuy}\` | — |`);
  md.push("");

  md.push("## 2. Surface Friction Diff (Normalized Routes)");
  md.push(`### Resolved in ${labelB}`);
  if (resolvedSurfaces.length === 0) md.push("_None_\n");
  else {
    for (const r of resolvedSurfaces) {
      md.push(`- **\`${r.key}\`** — cleared ${r.countA} finding(s) _(was: ${r.sample})_`);
    }
    md.push("");
  }

  md.push(`### New / Regressed in ${labelB}`);
  if (regressedSurfaces.length === 0) md.push("_None_\n");
  else {
    for (const r of regressedSurfaces) {
      md.push(`- **\`${r.key}\`** — ${r.countB} new finding(s) _(e.g., ${r.sample})_`);
    }
    md.push("");
  }

  md.push("### Persisted in Both Variants");
  if (persistedSurfaces.length === 0) md.push("_None_\n");
  else {
    for (const p of persistedSurfaces) {
      md.push(
        `- **\`${p.key}\`** — ${p.countA} → ${p.countB} finding(s) _(latest: ${p.sampleB})_`,
      );
    }
    md.push("");
  }

  fs.writeFileSync(outPath, `${md.join("\n")}\n`, "utf8");
  console.log(
    JSON.stringify(
      {
        status: "runs_compared",
        outPath,
        verdict,
        deltas: {
          sus: a.sus !== null && b.sus !== null ? Math.round((b.sus - a.sus) * 10) / 10 : null,
          avgSeq:
            a.avgSeq !== null && b.avgSeq !== null
              ? Math.round((b.avgSeq - a.avgSeq) * 100) / 100
              : null,
          wrongTurns: b.wrongTurns - a.wrongTurns,
          blockersAndHigh: b.blockersAndHigh - a.blockersAndHigh,
          workarounds: b.workarounds - a.workarounds,
          peakFrustration: b.peakFrustration - a.peakFrustration,
        },
        resolvedSurfaces: resolvedSurfaces.map((r) => r.key),
        regressedSurfaces: regressedSurfaces.map((r) => r.key),
      },
      null,
      2,
    ),
  );
}

function cmdValidate(flags) {
  const { abs, data } = loadSession(flags.session);
  const meters = ensureState(data);
  const runDir = path.dirname(abs);
  const notesFile = path.join(runDir, "CUSTOMER_NOTES.md");
  const reportFile = path.join(runDir, "CUSTOMER_SIMULATION_REPORT.md");

  const errors = [];
  const warnings = [];
  const realismWarnings = [];

  if (!fs.existsSync(notesFile)) errors.push("Missing CUSTOMER_NOTES.md");
  if (!Array.isArray(data.notes) || data.notes.length === 0) {
    errors.push("No customer notes logged in session.json");
  }
  if (!fs.existsSync(reportFile)) {
    warnings.push("CUSTOMER_SIMULATION_REPORT.md not rendered yet (run render-report)");
  }
  if (!Array.isArray(data.services) || data.services.length === 0) {
    warnings.push("No services logged via log-service");
  }
  if (!data.scores) {
    warnings.push("Overall scores not recorded via set-scores");
  } else {
    if (data.scores.sus === null || data.scores.sus === undefined) {
      warnings.push("SUS score not recorded in set-scores");
    } else if (data.scores.susMethod !== "computed-10-item") {
      realismWarnings.push(
        "SUS was entered freehand instead of computed from --sus-items (10 Likert answers); freehand SUS is prone to politeness anchoring",
      );
    }
  }
  if (
    meters.totalAbandonAlerts > 0 &&
    !data.notes.some((n) => n.type === "churn_point")
  ) {
    warnings.push(
      "Frustration/Trust threshold was crossed without an explicit --type churn_point note",
    );
  }

  let jargonLeaks = 0;
  let clicheCount = 0;
  let assistantBiasCount = 0;
  let ownershipLeakCount = 0;
  let wonderFormulaCount = 0;
  for (const n of data.notes || []) {
    if (n.type === "bug" && (!n.repro || !n.actual)) {
      warnings.push(`${n.id} is missing --repro or --actual details`);
    }
    if (n.type === "missing_feature" && !n.missingFeature) {
      errors.push(`${n.id} is missing --missing-feature spec`);
    }
    if (n.type === "mental_model" && !n.assumed) {
      errors.push(`${n.id} is missing --assumed mental model statement`);
    }
    const qWarns = lintQuoteRealism(n.quote || "", n.type);
    for (const w of qWarns) {
      if (w.includes("jargon")) jargonLeaks += 1;
      if (w.includes("formulaic")) clicheCount += 1;
      if (w.includes("Assistant-bias") || w.includes("written essay") || w.includes("semicolon")) {
        assistantBiasCount += 1;
      }
      if (w.includes("Ownership-framing")) ownershipLeakCount += 1;
      realismWarnings.push(`${n.id}: ${w}`);
    }
    if (/\bI wonder why\b/i.test(n.quote || "")) wonderFormulaCount += 1;
  }

  if (wonderFormulaCount >= 3) {
    realismWarnings.push(
      `Formulaic opener 'I wonder why...' repeated ${wonderFormulaCount} times — quotes sound quota-generated rather than natural`,
    );
  }

  const blockers = (data.notes || []).filter(
    (n) => n.severity === "blocker" || n.type === "churn_point",
  ).length;
  const avgSeq = averageSeq(data.turns);
  if (data.scores && blockers > 0 && (data.scores.sus ?? 0) >= 75) {
    realismWarnings.push(
      `Possible sycophancy: SUS=${data.scores.sus} despite ${blockers} blocker/churn event(s)`,
    );
  }
  if (data.scores && blockers > 0 && data.scores.wouldBuy === "yes") {
    realismWarnings.push(
      `Possible sycophancy: wouldBuy='yes' despite ${blockers} blocker/churn event(s)`,
    );
  }
  if (data.scores && avgSeq !== null && avgSeq <= 3.5 && (data.scores.sus ?? 0) >= 72) {
    realismWarnings.push(
      `Score mismatch: average post-task SEQ is ${avgSeq}/7 yet SUS is ${data.scores.sus}/100`,
    );
  }

  if (
    ["signup", "full-suite", "signup+full-suite", "ab-test"].includes(data.preset) &&
    !(data.notes || []).some((n) => n.type === "mental_model")
  ) {
    realismWarnings.push(
      "No mental_model comprehension probe logged — add at least 1 probe on pricing, save, or send behavior",
    );
  }

  const ok = errors.length === 0;
  console.log(
    JSON.stringify(
      {
        status: ok ? "valid" : "invalid",
        schemaVersion: data.schemaVersion || 3,
        skillVersion: data.skillVersion || "3.1",
        sessionFile: abs,
        noteCount: (data.notes || []).length,
        missionCount: (data.missions || []).length,
        turnCount: (data.turns || []).length,
        serviceCount: (data.services || []).length,
        avgSeq,
        meters: {
          taskFrustration: meters.taskFrustration,
          peakFrustration: meters.peakFrustration,
          frustrationThreshold: meters.frustrationThreshold,
          trust: meters.trust,
          perceivedValue: meters.perceivedValue,
        },
        realismAudit: {
          jargonLeaks,
          clicheCount,
          assistantBiasCount,
          ownershipLeakCount,
          realismWarningCount: realismWarnings.length,
        },
        errors,
        warnings,
        realismWarnings,
      },
      null,
      2,
    ),
  );

  if (!ok) process.exit(1);
}

function runSelfTest() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "customer-sim-v31-selftest-"));
  try {
    const run1 = path.join(tmpDir, "panelist-1");
    const run2 = path.join(tmpDir, "panelist-2");
    const runCand = path.join(tmpDir, "candidate-b");
    const s1 = path.join(run1, "session.json");
    const s2 = path.join(run2, "session.json");
    const sCand = path.join(runCand, "session.json");
    const r1 = path.join(run1, "CUSTOMER_SIMULATION_REPORT.md");
    const r2 = path.join(run2, "CUSTOMER_SIMULATION_REPORT.md");
    const rCand = path.join(runCand, "CUSTOMER_SIMULATION_REPORT.md");
    const panelOut = path.join(tmpDir, "PANEL_SIMULATION_REPORT.md");
    const abOut = path.join(tmpDir, "AB_COMPARISON_REPORT.md");
    const fakeShot = path.join(run1, "screenshots", "01-test.png");
    const groundingSrc = path.join(tmpDir, "real-tickets.txt");

    fs.writeFileSync(
      groundingSrc,
      `- Ticket #104: "I clicked Send on an invoice thinking it would let me preview first and it emailed my client with a typo!"\n- Review: "Why does every tool make me re-type the same 4 wedding packages every single time?"\n`,
      "utf8",
    );

    // 1. Verify expanded Assistant-Bias & Ownership-Leak linter catches subtle RLHF tells
    const biasChecks = lintQuoteRealism(
      "While the layout is generally intuitive, it would be helpful if your app had a clearer indication before submitting.",
      "confusion",
    );
    if (biasChecks.length < 3) {
      fail(`Self-test failed: expected >=3 assistant-bias/ownership warnings, got ${biasChecks.length}`);
    }

    // 2. Panelist 1 / Variant A (Baseline) with --grounding-file + build-persona-card
    cmdInit({
      out: run1,
      preset: "full-suite",
      url: "https://example.app",
      "variant-label": "Variant A",
      viewport: "1024x768",
      persona: "Busy Solo Owner (Skimmer)",
      driver: "browser-subagent",
      "actor-isolation": "isolated-subagent",
      "patience-budget": "65",
      trust: "80",
      value: "50",
      "grounding-file": groundingSrc,
    });
    cmdBuildPersonaCard({
      session: s1,
      name: "Maya Chen",
      role: "Solo creative business owner",
      "prior-tools": "Gmail, Google Calendar, Canva, Venmo",
      "switching-trigger": "Comparing against spreadsheets after a price hike",
    });
    fs.writeFileSync(fakeShot, "PNG_PLACEHOLDER", "utf8");

    cmdStartMission({
      session: s1,
      title: "Send updated client invoice",
      goal: "Update event date and send a split payment invoice before leaving",
      urgency: "high",
      context: "Client texted 10 minutes ago asking for an updated link",
    });

    cmdLogNote({
      session: s1,
      type: "thought",
      area: "Home",
      url: "https://example.app/home",
      "latent-state": "rushed, scanning only large buttons",
      quote: "Okay I have ten minutes — let me find where Hannah's invoice is.",
      summary: "Actor scans workspace home for client billing entry point.",
      screenshot: fakeShot,
    });
    cmdLogNote({
      session: s1,
      type: "wording",
      severity: "medium",
      area: "Onboarding",
      url: "https://example.app/onboarding",
      "latent-state": "mildly annoyed, blaming self for not knowing the word",
      quote: "Workspace slug? Am I supposed to make something up here or is that a code?",
      summary: "Unexplained technical term 'workspace slug' causes hesitation.",
      expected: "Replace 'Workspace slug' with 'Your web link (e.g., cedar-and-light)'",
    });
    cmdLogNote({
      session: s1,
      type: "mental_model",
      severity: "high",
      area: "Invoicing",
      url: "https://example.app/billing/104",
      "latent-state": "anxious about emailing a real client by mistake",
      quote: "Wait—if I hit Send right now is it going to email Hannah immediately or show me what it looks like first?",
      summary: "Ambiguous Send button creates consequence anxiety.",
      assumed: "Clicking Send might fire a live email to the client with no preview step.",
      reality: "Pending Phase 4 code check.",
    });
    cmdLogNote({
      session: s1,
      type: "workaround",
      severity: "high",
      area: "Invoicing",
      url: "https://example.app/billing/104",
      "latent-state": "frustrated, improvising to get it done fast",
      quote: "I don't see anywhere to add a repeat-client discount, so I'll just add a line item for minus two hundred bucks.",
      summary: "Actor improvised negative line item because discount control was missing or buried.",
    });
    cmdLogNote({
      session: s1,
      type: "bug",
      severity: "blocker",
      area: "Forms",
      url: "https://example.app/forms/new",
      "latency-ms": "4200",
      "latent-state": "confused then deflated; first assumes user error",
      quote: "Wait, did I forget to hit save? I definitely clicked it twice and now the whole thing is blank.",
      summary: "New form silently fails to persist after clicking Save.",
      repro: "1. Open Forms. 2. Click New Form. 3. Enter title and click Save. 4. Refresh page.",
      expected: "Form saves with confirmation and persists after refresh.",
      actual: "No visual confirmation; form vanishes on reload. [Telemetry: POST /api/forms -> 500]",
      screenshot: fakeShot,
    });
    cmdLogNote({
      session: s1,
      type: "churn_point",
      severity: "blocker",
      area: "Forms",
      url: "https://example.app/forms/new",
      "latent-state": "done with this task, losing confidence in reliability",
      quote: "Nope, I'm not typing all of that again. I'd just send a Google Form and deal with this later.",
      summary: "Task abandonment threshold crossed after silent form data loss.",
      screenshot: fakeShot,
    });
    cmdLogNote({
      session: s1,
      type: "missing_feature",
      severity: "high",
      area: "Invoicing",
      url: "https://example.app/billing/104",
      "latent-state": "impatient re-entering identical items",
      quote: "Can I not just copy the one I sent last month? I sell the exact same three packages every week.",
      summary: "Actor looked for duplicate/copy action on an existing invoice.",
      "missing-feature": "Duplicate Invoice & Saved Package Presets — Let owners clone a past invoice in one click.",
    });

    cmdStartMission({
      session: s1,
      title: "Check client gallery delivery",
      goal: "Preview what the client sees when opening a photo gallery on their phone",
      urgency: "low",
    });

    cmdLogNote({
      session: s1,
      type: "delight",
      area: "Galleries",
      url: "https://example.app/galleries/55",
      "latent-state": "relieved and genuinely impressed",
      quote: "Okay, this part actually looks really sharp — my logo is already at the top.",
      summary: "Client gallery preview carries studio branding seamlessly.",
    });
    cmdLogTurn({
      session: s1,
      task: "Upload studio logo",
      goal: "Add logo to invoices and client portal",
      url: "https://example.app/settings/brand",
      "first-guess": "Invoicing header",
      "actual-location": "Settings -> Brand Identity",
      "wrong-turns": "2",
      steps: "4",
      seq: "3",
      outcome: "completed",
    });
    cmdLogTurn({
      session: s1,
      task: "Save new inquiry form",
      goal: "Create and save a wedding inquiry form",
      url: "https://example.app/forms/new",
      "first-guess": "Forms -> New Form",
      "actual-location": "Forms -> New Form",
      "wrong-turns": "0",
      steps: "5",
      seq: "1",
      outcome: "abandoned",
    });
    cmdLogService({
      session: s1,
      service: "Forms",
      url: "https://example.app/forms",
      status: "broken",
      summary: "Form builder silently drops new forms on save.",
    });
    cmdLogService({
      session: s1,
      service: "Invoicing",
      url: "https://example.app/billing",
      status: "friction",
      summary: "Send button creates email anxiety and discounts/cloning require workarounds.",
    });
    cmdSetScores({
      session: s1,
      clarity: "6.5",
      design: "7.5",
      reliability: "3.5",
      completeness: "6.5",
      "sus-items": "3,4,3,3,3,4,3,4,2,3",
      "would-buy": "not-yet",
      "value-vs-hassle": "The gallery looks great, but losing a whole form makes me nervous to move my real clients over.",
      verdict: "I want to like this because the gallery is clean, but losing my work on Forms is a dealbreaker until it's rock-solid.",
    });
    cmdRenderReport({ session: s1, out: r1 });
    cmdValidate({ session: s1 });

    // 3. Panelist 2 (Skeptic) for merge-panel URL convergence check
    cmdInit({
      out: run2,
      preset: "full-suite",
      url: "https://example.app",
      viewport: "1440x900",
      persona: "Cautious Business Owner (Skeptic)",
      driver: "browser-subagent",
      "patience-budget": "60",
      trust: "65",
    });
    cmdLogNote({
      session: s2,
      type: "mental_model",
      severity: "high",
      area: "Billing & Payments",
      url: "https://example.app/billing/888",
      quote: "Hold on, is this taking a processing cut or emailing the client right when I click Send?",
      summary: "Unclear fee disclosure and immediate-send behavior on invoice screen.",
      assumed: "Send might charge an undisclosed fee or send without review.",
    });
    cmdLogNote({
      session: s2,
      type: "bug",
      severity: "high",
      area: "Lead Forms",
      url: "https://example.app/forms/new",
      quote: "Everything I typed just disappeared when I refreshed the page.",
      summary: "Form does not persist across page reload.",
      repro: "1. Create form. 2. Save. 3. Reload.",
      expected: "Form persists.",
      actual: "List is empty after reload.",
    });
    cmdLogService({
      session: s2,
      service: "Billing & Payments",
      url: "https://example.app/billing",
      status: "friction",
      summary: "Fee transparency and Send preview are unclear.",
    });
    cmdSetScores({
      session: s2,
      clarity: "6",
      design: "7.5",
      reliability: "4",
      completeness: "6.5",
      "sus-items": "2,4,3,3,3,3,3,4,2,3",
      "would-buy": "not-yet",
      "value-vs-hassle": "Too risky to trust with client billing right now.",
      verdict: "Not switching off spreadsheets until saving works reliably and billing fees are spelled out.",
    });
    cmdRenderReport({ session: s2, out: r2 });
    cmdValidate({ session: s2 });
    cmdMergePanel({ sessions: `${s1},${s2}`, out: panelOut });

    // 4. Variant B (Post-Fix Candidate) for compare-runs A/B diff test!
    cmdInit({
      out: runCand,
      preset: "ab-test",
      url: "https://example.app",
      "variant-label": "Variant B",
      viewport: "1024x768",
      persona: "Busy Solo Owner (Skimmer)",
      driver: "browser-subagent",
      "patience-budget": "65",
      trust: "80",
      value: "50",
    });
    cmdLogNote({
      session: sCand,
      type: "mental_model",
      severity: "info",
      area: "Invoicing",
      url: "https://example.app/billing/205",
      quote: "Nice, it literally says Preview before sending — so I know Hannah won't get it until I check it.",
      summary: "Clear preview step removes send anxiety.",
      assumed: "Clicking Preview shows the exact email before anything is sent.",
      reality: "Confirmed on screen.",
    });
    cmdLogNote({
      session: sCand,
      type: "delight",
      area: "Forms",
      url: "https://example.app/forms/new",
      quote: "Saved right away and it's still there after refreshing.",
      summary: "Form save and reload persistence now work cleanly.",
    });
    cmdLogTurn({
      session: sCand,
      task: "Save new inquiry form",
      goal: "Create and save a wedding inquiry form",
      url: "https://example.app/forms/new",
      "first-guess": "Forms -> New Form",
      "actual-location": "Forms -> New Form",
      "wrong-turns": "0",
      steps: "3",
      seq: "6",
      outcome: "completed",
    });
    cmdLogService({
      session: sCand,
      service: "Forms",
      url: "https://example.app/forms",
      status: "passed",
      summary: "Saves cleanly and survives reload.",
    });
    cmdSetScores({
      session: sCand,
      clarity: "8.5",
      design: "8",
      reliability: "9",
      completeness: "8",
      "sus-items": "4,2,5,1,4,2,5,2,4,2",
      "would-buy": "yes",
      "value-vs-hassle": "Saves real time now that saving and previews feel dependable.",
      verdict: "Smooth enough that I'd actually switch from spreadsheets.",
    });
    cmdRenderReport({ session: sCand, out: rCand });
    cmdValidate({ session: sCand });
    cmdCompareRuns({
      baseline: s1,
      candidate: sCand,
      "label-a": "Variant A (Baseline)",
      "label-b": "Variant B (Redesigned)",
      out: abOut,
    });

    const s1Data = JSON.parse(fs.readFileSync(s1, "utf8"));
    const report1 = fs.readFileSync(r1, "utf8");
    const panelReport = fs.readFileSync(panelOut, "utf8");
    const abReport = fs.readFileSync(abOut, "utf8");

    if (!fs.existsSync(path.join(run1, "PERSONA_MEMORY.md"))) {
      fail("Self-test failed: PERSONA_MEMORY.md was not created");
    }
    if (!fs.existsSync(path.join(run1, "GROUNDING_EXCERPTS.md"))) {
      fail("Self-test failed: GROUNDING_EXCERPTS.md was not created");
    }
    if (!(s1Data.meters.peakFrustration >= 65 && s1Data.meters.taskFrustration < s1Data.meters.peakFrustration)) {
      fail("Self-test failed: frustration carryover decay failed");
    }
    if (s1Data.scores.sus !== 40) {
      fail(`Self-test failed: expected computed SUS=40, got ${s1Data.scores.sus}`);
    }
    for (const snippet of ["PERSONA_MEMORY.md", "CHURN-001", "HACK-001", "MODEL-001", "40 / 100"]) {
      if (!report1.includes(snippet)) fail(`Self-test failed: report1 missing "${snippet}"`);
    }
    for (const snippet of ["route:/billing", "route:/forms", "2 / 2"]) {
      if (!panelReport.includes(snippet)) fail(`Self-test failed: panelReport missing "${snippet}"`);
    }
    for (const snippet of ["candidate-wins", "+42.5", "+4", "route:/forms"]) {
      if (!abReport.includes(snippet)) fail(`Self-test failed: abReport missing "${snippet}"`);
    }

    console.log(
      JSON.stringify(
        {
          status: "self_test_v31_passed",
          assistantBiasLinterHits: biasChecks.length,
          personaCardVerified: true,
          groundingIngestVerified: true,
          computedSusVerified: s1Data.scores.sus,
          abComparisonVerified: "candidate-wins (+42.5 SUS, +4 SEQ)",
        },
        null,
        2,
      ),
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function printHelp() {
  console.log(`Customer Simulator v3.1 Session Ledger CLI

Usage:
  session-ledger.mjs init --out <dir> --url <url> [--preset <name>] [--variant-label "<A|B>"] [--viewport <WxH>] [--persona <name>] [--driver <name>] [--actor-isolation <isolated-subagent|single-thread>] [--patience-budget <30-100>] [--trust <20-100>] [--value <0-100>] [--grounding "<notes>"] [--grounding-file <path>] [--modules <csv>]
  session-ledger.mjs build-persona-card --session <file> [--name "<name>"] [--role "<role>"] [--domain-literacy "<level>"] [--tech-fluency "<level>"] [--reading-depth "<desc>"] [--risk-aversion "<desc>"] [--urgency "<desc>"] [--switching-trigger "<desc>"] [--prior-tools "<csv>"] [--daily-frustrations "<text>"] [--money-anxieties "<text>"] [--sample-phrases "<text>"] [--grounding-file <path>]
  session-ledger.mjs start-mission --session <file> --title "<name>" --goal "<JTBD>" [--urgency <low|medium|high>] [--context "<situation>"]
  session-ledger.mjs log-note --session <file> --type <churn_point|bug|confusion|wording|design|missing_feature|workaround|mental_model|thought|delight> --quote "<raw actor speech>" --summary "<observer summary>" [--severity <blocker|high|medium|low|info>] [--area "<name>"] [--url "<url>"] [--mission "<MISSION-NNN>"] [--latent-state "<emotion/stance>"] [--assumed "<mental model>"] [--reality "<verified reality>"] [--repro "<steps>"] [--expected "<observer note>"] [--actual "<outcome + telemetry>"] [--missing-feature "<capability>"] [--latency-ms <n>] [--frustration-delta <n>] [--trust-delta <n>] [--value-delta <n>] [--screenshot "<path>"]
  session-ledger.mjs log-turn --session <file> --task "<name>" --goal "<text>" [--url "<url>"] [--mission "<MISSION-NNN>"] [--first-guess "<text>"] [--actual-location "<text>"] [--wrong-turns <n>] [--steps <n>] [--seq <1-7>] [--latency-ms <n>] [--outcome <completed|workaround|abandoned|blocked>]
  session-ledger.mjs log-service --session <file> --service "<name>" --status <passed|friction|broken|blocked|skipped> --summary "<text>" [--url "<url>"]
  session-ledger.mjs set-scores --session <file> --clarity <1-10> --design <1-10> --reliability <1-10> --completeness <1-10> --sus-items "<10 comma-separated 1-5 ratings>" --would-buy <yes|maybe|not-yet> [--value-vs-hassle "<trade-off>"] --verdict "<blunt customer verdict>"
  session-ledger.mjs render-report --session <file> [--out <report.md>]
  session-ledger.mjs merge-panel --sessions <a.json,b.json,...> [--out <PANEL_SIMULATION_REPORT.md>]
  session-ledger.mjs compare-runs --baseline <a.json> --candidate <b.json> [--label-a "<name>"] [--label-b "<name>"] [--out <AB_COMPARISON_REPORT.md>]
  session-ledger.mjs validate --session <file>
  session-ledger.mjs --self-test
`);
}

const { positional, flags } = parseArgs(process.argv.slice(2));
const cmd = positional[0];

if (flags["self-test"] || cmd === "self-test") {
  runSelfTest();
} else if (!cmd || flags.help || cmd === "help") {
  printHelp();
} else if (cmd === "init") {
  cmdInit(flags);
} else if (cmd === "build-persona-card") {
  cmdBuildPersonaCard(flags);
} else if (cmd === "start-mission") {
  cmdStartMission(flags);
} else if (cmd === "log-note") {
  cmdLogNote(flags);
} else if (cmd === "log-turn") {
  cmdLogTurn(flags);
} else if (cmd === "log-safety-block") {
  cmdLogSafetyBlock(flags);
} else if (cmd === "log-service") {
  cmdLogService(flags);
} else if (cmd === "set-scores") {
  cmdSetScores(flags);
} else if (cmd === "render-report") {
  cmdRenderReport(flags);
} else if (cmd === "merge-panel") {
  cmdMergePanel(flags);
} else if (cmd === "compare-runs") {
  cmdCompareRuns(flags);
} else if (cmd === "validate") {
  cmdValidate(flags);
} else {
  fail(`Unknown command "${cmd}". Run with --help for usage.`);
}
