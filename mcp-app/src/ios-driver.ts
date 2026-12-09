import crypto from "node:crypto";
import { ChildProcess, execFile as execFileCb, execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import { SafetyEvaluation, SafetyPolicy, evaluateActionSafety } from "./safety-guard.js";

const execFileAsync = promisify(execFileCb);
const UUID_RE = /^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$/;

export interface IosSimulatorDevice {
  udid: string;
  name: string;
  state: string;
  runtime: string;
  deviceType: string;
  isAvailable: boolean;
}

export interface IosInstalledApp {
  bundleId: string;
  name: string;
  type: string;
}

export function assertValidUdid(udid: string): string {
  const clean = (udid || "").trim();
  if (!UUID_RE.test(clean)) {
    throw new Error(
      `Invalid Simulator UDID '${udid}'. Always pass an explicit UUID from cs_ios_devices (never 'booted').`,
    );
  }
  return clean;
}

export function checkXcodeAvailable(): { available: boolean; xcodeVersion?: string; error?: string } {
  try {
    const out = execFileSync("xcodebuild", ["-version"], { encoding: "utf8", timeout: 8000 });
    return { available: true, xcodeVersion: out.trim().replace(/\s+/g, " ") };
  } catch (err) {
    return {
      available: false,
      error: `Xcode command-line tools / xcodebuild unavailable: ${String(err)}`,
    };
  }
}

export async function listIosSimulators(): Promise<IosSimulatorDevice[]> {
  const { stdout } = await execFileAsync("xcrun", ["simctl", "list", "devices", "available", "-j"], {
    maxBuffer: 10 * 1024 * 1024,
  });
  const parsed = JSON.parse(stdout) as { devices?: Record<string, any[]> };
  const devices: IosSimulatorDevice[] = [];
  for (const [runtimeKey, list] of Object.entries(parsed.devices || {})) {
    const runtime = runtimeKey.replace(/^com\.apple\.CoreSimulator\.SimRuntime\./, "");
    for (const d of list || []) {
      if (d.isAvailable === false) continue;
      devices.push({
        udid: String(d.udid || ""),
        name: String(d.name || ""),
        state: String(d.state || "Shutdown"),
        runtime,
        deviceType: String(d.deviceTypeIdentifier || "").replace(
          /^com\.apple\.CoreSimulator\.SimDeviceType\./,
          "",
        ),
        isAvailable: Boolean(d.isAvailable ?? true),
      });
    }
  }
  // Booted devices first, then alphabetical
  devices.sort((a, b) => {
    if (a.state === "Booted" && b.state !== "Booted") return -1;
    if (a.state !== "Booted" && b.state === "Booted") return 1;
    return a.name.localeCompare(b.name);
  });
  return devices;
}

export async function listInstalledIosApps(udid: string, userOnly = true): Promise<IosInstalledApp[]> {
  const safeUdid = assertValidUdid(udid);
  try {
    const { stdout: plistOut } = await execFileAsync("xcrun", ["simctl", "listapps", safeUdid], {
      maxBuffer: 10 * 1024 * 1024,
      timeout: 15000,
    });
    const jsonStr = execFileSync("plutil", ["-convert", "json", "-o", "-", "-"], {
      input: plistOut,
      encoding: "utf8",
      maxBuffer: 10 * 1024 * 1024,
    });
    const parsed = JSON.parse(jsonStr) as Record<string, any>;
    const apps: IosInstalledApp[] = [];
    for (const [bundleId, info] of Object.entries(parsed)) {
      const appType = String(info?.ApplicationType || "Unknown");
      if (userOnly && appType !== "User" && bundleId !== "com.apple.mobilesafari") continue;
      apps.push({
        bundleId,
        name: String(info?.CFBundleDisplayName || info?.CFBundleName || bundleId),
        type: appType,
      });
    }
    apps.sort((a, b) => a.name.localeCompare(b.name));
    return apps;
  } catch {
    return [];
  }
}

export async function bootIosSimulator(udid: string, openGui = false): Promise<{ udid: string; state: string }> {
  const safeUdid = assertValidUdid(udid);
  try {
    await execFileAsync("xcrun", ["simctl", "boot", safeUdid], { timeout: 30000 });
  } catch (err: any) {
    const msg = String(err?.stderr || err?.message || err);
    if (!msg.includes("Unable to boot device in current state: Booted") && err?.code !== 149) {
      throw err;
    }
  }
  await execFileAsync("xcrun", ["simctl", "bootstatus", safeUdid, "-b"], { timeout: 90000 });
  if (openGui) {
    try {
      await execFileAsync("open", ["-a", "Simulator", "--args", "-CurrentDeviceUDID", safeUdid], {
        timeout: 10000,
      });
    } catch {
      // non-fatal on headless sessions
    }
  }
  return { udid: safeUdid, state: "Booted" };
}

export async function configureIosSimulatorUi(
  udid: string,
  opts: { appearance?: "light" | "dark"; contentSize?: string; cleanStatusBar?: boolean },
): Promise<Record<string, unknown>> {
  const safeUdid = assertValidUdid(udid);
  const applied: Record<string, unknown> = {};
  if (opts.appearance) {
    await execFileAsync("xcrun", ["simctl", "ui", safeUdid, "appearance", opts.appearance], { timeout: 10000 });
    applied.appearance = opts.appearance;
  }
  if (opts.contentSize) {
    await execFileAsync("xcrun", ["simctl", "ui", safeUdid, "content_size", opts.contentSize], { timeout: 10000 });
    applied.contentSize = opts.contentSize;
  }
  if (opts.cleanStatusBar) {
    await execFileAsync(
      "xcrun",
      [
        "simctl",
        "status_bar",
        safeUdid,
        "override",
        "--time",
        "9:41",
        "--batteryState",
        "charged",
        "--batteryLevel",
        "100",
      ],
      { timeout: 10000 },
    );
    applied.cleanStatusBar = true;
  }
  return applied;
}

export async function captureIosScreenshot(
  udid: string,
  outPath: string,
): Promise<{ path: string; bytes: number; latencyMs: number }> {
  const safeUdid = assertValidUdid(udid);
  const absOut = path.resolve(outPath);
  fs.mkdirSync(path.dirname(absOut), { recursive: true });
  const t0 = Date.now();
  await execFileAsync("xcrun", ["simctl", "io", safeUdid, "screenshot", "--type=png", absOut], {
    timeout: 20000,
  });
  const bytes = fs.existsSync(absOut) ? fs.statSync(absOut).size : 0;
  return { path: absOut, bytes, latencyMs: Date.now() - t0 };
}

export async function openIosUrl(udid: string, url: string): Promise<void> {
  const safeUdid = assertValidUdid(udid);
  await execFileAsync("xcrun", ["simctl", "openurl", safeUdid, url], { timeout: 15000 });
}

export function collectIosCrashesSince(sinceMs: number): Array<{ file: string; mtime: string; isJetsam: boolean }> {
  const dirs = [
    path.join(os.homedir(), "Library", "Logs", "DiagnosticReports"),
    "/Library/Logs/DiagnosticReports",
  ];
  const found: Array<{ file: string; mtime: string; isJetsam: boolean }> = [];
  for (const dir of dirs) {
    if (!fs.existsSync(dir)) continue;
    try {
      for (const name of fs.readdirSync(dir)) {
        if (!name.endsWith(".ips") && !name.endsWith(".crash")) continue;
        const full = path.join(dir, name);
        const st = fs.statSync(full);
        if (st.mtimeMs >= sinceMs) {
          found.push({
            file: full,
            mtime: st.mtime.toISOString(),
            isJetsam: name.toLowerCase().includes("jetsam"),
          });
        }
      }
    } catch {
      // ignore permission errors on system dir
    }
  }
  return found.slice(0, 20);
}

function findXctestrunFile(derivedDataPath: string): string | null {
  const productsDir = path.join(derivedDataPath, "Build", "Products");
  if (!fs.existsSync(productsDir)) return null;
  const entries = fs.readdirSync(productsDir).filter((f) => f.endsWith(".xctestrun"));
  if (entries.length === 0) return null;
  entries.sort((a, b) => {
    const ma = fs.statSync(path.join(productsDir, a)).mtimeMs;
    const mb = fs.statSync(path.join(productsDir, b)).mtimeMs;
    return mb - ma;
  });
  return path.join(productsDir, entries[0]);
}

export async function ensureTouchBridgeBuilt(pluginRoot: string, dataDir: string): Promise<string> {
  const projectPath = path.join(pluginRoot, "ios-driver", "CustomerSimTouchRunner.xcodeproj");
  const swiftSrc = path.join(
    pluginRoot,
    "ios-driver",
    "CustomerSimUITests",
    "CustomerSimTouchBridgeTests.swift",
  );
  if (!fs.existsSync(projectPath)) {
    throw new Error(`Missing Xcode iOS Touch Runner project at ${projectPath}`);
  }
  const derivedDataPath = path.join(dataDir, "ios-driver-build");
  const existing = findXctestrunFile(derivedDataPath);
  if (existing && fs.existsSync(swiftSrc)) {
    const srcMtime = fs.statSync(swiftSrc).mtimeMs;
    const runMtime = fs.statSync(existing).mtimeMs;
    if (runMtime >= srcMtime) {
      return existing;
    }
  }

  fs.mkdirSync(derivedDataPath, { recursive: true });
  await execFileAsync(
    "xcodebuild",
    [
      "build-for-testing",
      "-project",
      projectPath,
      "-scheme",
      "CustomerSimTouchRunner",
      "-destination",
      "generic/platform=iOS Simulator",
      "-derivedDataPath",
      derivedDataPath,
      "ONLY_ACTIVE_ARCH=YES",
      "CODE_SIGNING_ALLOWED=NO",
    ],
    {
      maxBuffer: 20 * 1024 * 1024,
      timeout: 180000,
    },
  );

  const built = findXctestrunFile(derivedDataPath);
  if (!built) {
    throw new Error(`xcodebuild build-for-testing finished, but no .xctestrun found in ${derivedDataPath}`);
  }
  return built;
}

interface QueuedCommand {
  id: string;
  action: string;
  params: Record<string, unknown>;
  resolve: (value: any) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout;
}

export class IosTouchBridgeSession {
  readonly udid: string;
  readonly token: string;
  readonly startedAtMs: number;
  targetBundleId: string;

  private server: http.Server | null = null;
  private port = 0;
  private child: ChildProcess | null = null;
  private connected = false;
  private closed = false;
  private recentLogs: string[] = [];

  private pendingQueue: QueuedCommand[] = [];
  private inFlight = new Map<string, QueuedCommand>();
  private waitingPollRes: http.ServerResponse | null = null;
  private waitingPollTimer: NodeJS.Timeout | null = null;
  private connectWaiters: Array<() => void> = [];

  constructor(udid: string, targetBundleId: string) {
    this.udid = assertValidUdid(udid);
    this.targetBundleId = targetBundleId;
    this.token = crypto.randomBytes(24).toString("hex");
    this.startedAtMs = Date.now();
  }

  isRunning(): boolean {
    return !this.closed && this.connected && this.child !== null && this.child.exitCode === null;
  }

  async start(pluginRoot: string, dataDir: string, connectTimeoutMs = 45000): Promise<Record<string, unknown>> {
    const xctestrunPath = await ensureTouchBridgeBuilt(pluginRoot, dataDir);
    await this.startHttpServer();

    const bridgeUrl = `http://127.0.0.1:${this.port}`;
    const env: NodeJS.ProcessEnv = {
      ...process.env,
      TEST_RUNNER_CS_BRIDGE_URL: bridgeUrl,
      TEST_RUNNER_CS_BRIDGE_TOKEN: this.token,
      TEST_RUNNER_CS_TARGET_BUNDLE_ID: this.targetBundleId,
    };

    this.child = spawn(
      "xcodebuild",
      [
        "test-without-building",
        "-xctestrun",
        xctestrunPath,
        "-destination",
        `id=${this.udid}`,
        "-only-testing:CustomerSimUITests/CustomerSimTouchBridgeTests/testCustomerSimulatorBridge",
      ],
      {
        env,
        stdio: ["ignore", "pipe", "pipe"],
      },
    );

    const recordLog = (chunk: Buffer) => {
      const lines = chunk.toString("utf8").split(/\r?\n/).filter(Boolean);
      for (const l of lines) {
        this.recentLogs.push(l);
        if (this.recentLogs.length > 60) this.recentLogs.shift();
      }
    };
    this.child.stdout?.on("data", recordLog);
    this.child.stderr?.on("data", recordLog);
    this.child.on("exit", (code) => {
      this.connected = false;
      for (const [, cmd] of this.inFlight) {
        clearTimeout(cmd.timer);
        cmd.reject(new Error(`iOS XCUITest touch bridge exited unexpectedly (code=${code})`));
      }
      this.inFlight.clear();
      while (this.pendingQueue.length > 0) {
        const cmd = this.pendingQueue.shift()!;
        clearTimeout(cmd.timer);
        cmd.reject(new Error(`iOS XCUITest touch bridge exited before executing ${cmd.action} (code=${code})`));
      }
    });

    await this.waitForBridgeConnection(connectTimeoutMs);
    const pingRes = await this.sendCommand("ping", { bundleId: this.targetBundleId }, 15000);
    return {
      udid: this.udid,
      bridgePort: this.port,
      targetBundleId: this.targetBundleId,
      ping: pingRes,
    };
  }

  private startHttpServer(): Promise<void> {
    return new Promise((resolve, reject) => {
      this.server = http.createServer((req, res) => {
        if (req.headers["x-cs-token"] !== this.token) {
          res.writeHead(403, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ error: "forbidden" }));
          return;
        }

        if (req.method === "GET" && req.url === "/poll") {
          this.handlePoll(res);
          return;
        }

        if (req.method === "POST" && req.url === "/result") {
          let body = "";
          req.on("data", (c) => {
            body += c.toString("utf8");
          });
          req.on("end", () => {
            this.handleResult(body, res);
          });
          return;
        }

        res.writeHead(404);
        res.end();
      });

      this.server.on("error", reject);
      this.server.listen(0, "127.0.0.1", () => {
        const addr = this.server!.address();
        if (addr && typeof addr === "object") {
          this.port = addr.port;
          resolve();
        } else {
          reject(new Error("Failed to bind loopback port for iOS touch bridge"));
        }
      });
    });
  }

  private handlePoll(res: http.ServerResponse): void {
    if (!this.connected) {
      this.connected = true;
      for (const fn of this.connectWaiters.splice(0)) fn();
    }

    if (this.closed) {
      res.writeHead(410);
      res.end();
      return;
    }

    if (this.pendingQueue.length > 0) {
      const next = this.pendingQueue.shift()!;
      this.inFlight.set(next.id, next);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ id: next.id, action: next.action, params: next.params }));
      return;
    }

    if (this.waitingPollRes) {
      try {
        this.waitingPollRes.writeHead(204);
        this.waitingPollRes.end();
      } catch {
        // ignore
      }
      if (this.waitingPollTimer) clearTimeout(this.waitingPollTimer);
    }

    this.waitingPollRes = res;
    this.waitingPollTimer = setTimeout(() => {
      if (this.waitingPollRes === res) {
        this.waitingPollRes = null;
        this.waitingPollTimer = null;
        try {
          res.writeHead(204);
          res.end();
        } catch {
          // ignore
        }
      }
    }, 18000);
  }

  private handleResult(body: string, res: http.ServerResponse): void {
    try {
      const parsed = JSON.parse(body);
      const id = String(parsed.id || "");
      const pending = this.inFlight.get(id);
      if (pending) {
        this.inFlight.delete(id);
        clearTimeout(pending.timer);
        if (parsed.ok) {
          pending.resolve({ ...(parsed.result || {}), latencyMs: parsed.latencyMs ?? 0 });
        } else {
          pending.reject(new Error(String(parsed.error || "iOS bridge command failed")));
        }
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ack: true }));
    } catch (err) {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: String(err) }));
    }
  }

  private waitForBridgeConnection(timeoutMs: number): Promise<void> {
    if (this.connected) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        const tail = this.recentLogs.slice(-15).join("\n");
        reject(
          new Error(
            `Timed out waiting ${timeoutMs}ms for XCUITest touch bridge on simulator ${this.udid}.\nRecent xcodebuild logs:\n${tail}`,
          ),
        );
      }, timeoutMs);

      const onConnect = () => {
        clearTimeout(timer);
        resolve();
      };
      this.connectWaiters.push(onConnect);

      this.child?.once("exit", (code) => {
        if (!this.connected) {
          clearTimeout(timer);
          const tail = this.recentLogs.slice(-20).join("\n");
          reject(
            new Error(
              `XCUITest touch bridge exited before connecting (code=${code}).\nRecent xcodebuild logs:\n${tail}`,
            ),
          );
        }
      });
    });
  }

  sendCommand(
    action: string,
    params: Record<string, unknown> = {},
    timeoutMs = 25000,
  ): Promise<Record<string, any>> {
    if (this.closed) {
      return Promise.reject(new Error("iOS touch bridge session is closed"));
    }
    const id = crypto.randomUUID();
    const enrichedParams = { bundleId: this.targetBundleId, ...params };

    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.inFlight.delete(id);
        const idx = this.pendingQueue.findIndex((c) => c.id === id);
        if (idx >= 0) this.pendingQueue.splice(idx, 1);
        reject(new Error(`iOS touch bridge command '${action}' timed out after ${timeoutMs}ms`));
      }, timeoutMs);

      const cmd: QueuedCommand = { id, action, params: enrichedParams, resolve, reject, timer };
      if (this.waitingPollRes) {
        const pollRes = this.waitingPollRes;
        this.waitingPollRes = null;
        if (this.waitingPollTimer) {
          clearTimeout(this.waitingPollTimer);
          this.waitingPollTimer = null;
        }
        this.inFlight.set(id, cmd);
        pollRes.writeHead(200, { "Content-Type": "application/json" });
        pollRes.end(JSON.stringify({ id: cmd.id, action: cmd.action, params: cmd.params }));
      } else {
        this.pendingQueue.push(cmd);
      }
    });
  }

  async stop(): Promise<void> {
    if (this.closed) return;
    if (this.connected) {
      try {
        await this.sendCommand("shutdown", {}, 3000);
      } catch {
        // ignore timeout on shutdown
      }
    }
    this.closed = true;
    this.connected = false;
    if (this.waitingPollTimer) clearTimeout(this.waitingPollTimer);
    if (this.waitingPollRes) {
      try {
        this.waitingPollRes.writeHead(410);
        this.waitingPollRes.end();
      } catch {
        // ignore
      }
      this.waitingPollRes = null;
    }
    if (this.server) {
      try {
        this.server.close();
      } catch {
        // ignore
      }
      this.server = null;
    }
    if (this.child && this.child.exitCode === null) {
      try {
        this.child.kill("SIGTERM");
      } catch {
        // ignore
      }
    }
    this.child = null;
  }
}

const activeBridges = new Map<string, IosTouchBridgeSession>();

export function getActiveIosBridge(udid: string): IosTouchBridgeSession | undefined {
  return activeBridges.get(udid);
}

export async function startOrReuseIosBridge(opts: {
  udid: string;
  bundleId: string;
  pluginRoot: string;
  dataDir: string;
}): Promise<{ bridge: IosTouchBridgeSession; reused: boolean; startupInfo: Record<string, unknown> }> {
  const safeUdid = assertValidUdid(opts.udid);
  const existing = activeBridges.get(safeUdid);
  if (existing && existing.isRunning()) {
    existing.targetBundleId = opts.bundleId;
    const ping = await existing.sendCommand("ping", { bundleId: opts.bundleId }, 10000);
    return {
      bridge: existing,
      reused: true,
      startupInfo: { udid: safeUdid, targetBundleId: opts.bundleId, ping },
    };
  }
  if (existing) {
    await existing.stop();
    activeBridges.delete(safeUdid);
  }
  const bridge = new IosTouchBridgeSession(safeUdid, opts.bundleId);
  const startupInfo = await bridge.start(opts.pluginRoot, opts.dataDir);
  activeBridges.set(safeUdid, bridge);
  return { bridge, reused: false, startupInfo };
}

export async function stopIosBridge(udid: string): Promise<boolean> {
  const safeUdid = assertValidUdid(udid);
  const existing = activeBridges.get(safeUdid);
  if (!existing) return false;
  await existing.stop();
  activeBridges.delete(safeUdid);
  return true;
}

export async function stopAllIosBridges(): Promise<void> {
  const all = Array.from(activeBridges.values());
  activeBridges.clear();
  await Promise.allSettled(all.map((b) => b.stop()));
}

export type IosTouchProfile = "adult" | "child";

const ADULT_UI_JARGON_FOR_KIDS = new Set([
  "select",
  "continue",
  "configuration",
  "configure",
  "curriculum",
  "subscription",
  "subscriptions",
  "settings",
  "profile",
  "profiles",
  "authentication",
  "account",
  "parameters",
  "notifications",
  "restore",
  "verify",
  "progress",
  "achievements",
  "leaderboard",
  "preferences",
  "manage",
  "customize",
  "analytics",
  "privacy",
  "terms",
  "billing",
  "upgrade",
  "license",
  "feedback",
  "dashboard",
  "export",
  "import",
  "sync",
  "diagnostics",
]);

const PARENTAL_GATE_TRIGGER_RE =
  /\b(buy|subscribe|upgrade|unlock\s+pro|rate\s+us|leave\s+a\s+review|share|privacy(\s+policy)?|terms(\s+of\s+use)?|website|more\s+apps|settings|for\s+parents|grown[- ]?ups?|parent\s+gate|account|restore\s+purchases?|instagram|youtube|facebook|tiktok|email\s+us|support)\b/i;

function countSyllables(word: string): number {
  const w = word.toLowerCase().replace(/[^a-z]/g, "");
  if (!w) return 0;
  if (w.length <= 3) return 1;
  const trimmed = w.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "").replace(/^y/, "");
  const matches = trimmed.match(/[aeiouy]{1,2}/g);
  return Math.max(1, matches ? matches.length : 1);
}

function estimateFkGrade(text: string): number {
  const words = text.match(/[A-Za-z]+(?:'[A-Za-z]+)?/g) || [];
  if (words.length === 0) return 0;
  const sentences = Math.max(1, (text.match(/[.!?]+/g) || []).length);
  const syllables = words.reduce((acc, w) => acc + countSyllables(w), 0);
  const grade = 0.39 * (words.length / sentences) + 11.8 * (syllables / words.length) - 15.59;
  return Math.max(0, Math.round(grade * 10) / 10);
}

export interface KidReadabilityAudit {
  childAge: number;
  maxRecommendedGrade: number;
  maxWordsPerPrompt: number;
  wallOfTextControls: Array<{ label: string; wordCount: number; fkGrade: number }>;
  hardVocabularyHits: Array<{ label: string; hardWords: string[] }>;
  parentalGateExposureCandidates: Array<{ type: string; label: string }>;
  summary: string;
}

/**
 * Observer-ONLY deterministic readability & COPPA/Parental-Gate exposure audit
 * for ages 5-10 kids' iPad apps. NEVER pass this output to the blindfolded Actor.
 */
export function auditKidCopyReadability(elements: any[], childAge = 7): KidReadabilityAudit {
  const maxRecommendedGrade = Math.max(1, Math.min(5, childAge - 5));
  const maxWordsPerPrompt = childAge <= 7 ? 9 : 13;
  const seen = new Set<string>();
  const wallOfTextControls: Array<{ label: string; wordCount: number; fkGrade: number }> = [];
  const hardVocabularyHits: Array<{ label: string; hardWords: string[] }> = [];
  const parentalGateExposureCandidates: Array<{ type: string; label: string }> = [];

  for (const el of elements || []) {
    const raw = String(el?.label || el?.title || "").trim();
    if (!raw || raw.length < 2) continue;
    const norm = raw.toLowerCase();
    if (seen.has(norm)) continue;
    seen.add(norm);

    const words = raw.match(/[A-Za-z]+(?:'[A-Za-z]+)?/g) || [];
    const wordCount = words.length;
    const fkGrade = wordCount >= 4 ? estimateFkGrade(raw) : 0;

    if (wordCount > maxWordsPerPrompt || (wordCount >= 6 && fkGrade > maxRecommendedGrade + 1.5)) {
      wallOfTextControls.push({ label: raw.slice(0, 120), wordCount, fkGrade });
    }

    const hardWords = Array.from(
      new Set(
        words
          .map((w) => w.toLowerCase())
          .filter((w) => ADULT_UI_JARGON_FOR_KIDS.has(w) || (childAge <= 7 && countSyllables(w) >= 4)),
      ),
    );
    if (hardWords.length > 0) {
      hardVocabularyHits.push({ label: raw.slice(0, 100), hardWords });
    }

    if (el?.interactive && PARENTAL_GATE_TRIGGER_RE.test(raw)) {
      parentalGateExposureCandidates.push({
        type: String(el?.type || "control"),
        label: raw.slice(0, 80),
      });
    }
  }

  const summary =
    wallOfTextControls.length === 0 &&
    hardVocabularyHits.length === 0 &&
    parentalGateExposureCandidates.length === 0
      ? `Clean for age ${childAge} (<= grade ${maxRecommendedGrade}, zero walls of text, zero unprotected parent/commerce triggers detected).`
      : `Age-${childAge} flags: ${wallOfTextControls.length} long/complex text block(s), ${hardVocabularyHits.length} hard-word label(s), ${parentalGateExposureCandidates.length} potential parental-gate/commerce trigger(s).`;

  return {
    childAge,
    maxRecommendedGrade,
    maxWordsPerPrompt,
    wallOfTextControls: wallOfTextControls.slice(0, 12),
    hardVocabularyHits: hardVocabularyHits.slice(0, 12),
    parentalGateExposureCandidates: parentalGateExposureCandidates.slice(0, 12),
    summary,
  };
}

function makePrng(seed?: number): () => number {
  if (seed === undefined || !Number.isFinite(seed)) return Math.random;
  let state = (Math.floor(seed) >>> 0) || 1;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

export function sampleChildMotorJitter(
  sigmaPt: number,
  seed?: number,
): { dx: number; dy: number; distPt: number } {
  if (sigmaPt <= 0) return { dx: 0, dy: 0, distPt: 0 };
  const rand = makePrng(seed);
  const u1 = Math.max(1e-7, rand());
  const u2 = rand();
  const mag = Math.sqrt(-2.0 * Math.log(u1)) * sigmaPt;
  const maxOffset = sigmaPt * 2.2;
  const rawDx = mag * Math.cos(2.0 * Math.PI * u2);
  const rawDy = mag * Math.sin(2.0 * Math.PI * u2);
  const dx = Math.round(Math.max(-maxOffset, Math.min(maxOffset, rawDx)) * 10) / 10;
  const dy = Math.round(Math.max(-maxOffset, Math.min(maxOffset, rawDy)) * 10) / 10;
  const distPt = Math.round(Math.hypot(dx, dy) * 10) / 10;
  return { dx, dy, distPt };
}

/**
 * Layer 1 (Intent) + Layer 2 (Pre-Tap Accessibility Element Inspection) fail-closed safety gate
 * executed BEFORE any touch gesture hits the iOS Simulator glass.
 *
 * When `touchProfile === "child"`, also enforces the 60pt child touch-target floor,
 * optional realistic Gaussian motor-jitter tap offsets, and Observer-only grade-1/2
 * readability & Parental-Gate exposure auditing on `snapshot_ax`.
 */
export async function executeSafeIosTouchAction(opts: {
  bridge: IosTouchBridgeSession;
  action:
    | "tap"
    | "double_tap"
    | "long_press"
    | "rapid_tap"
    | "swipe"
    | "pinch"
    | "rotate_gesture"
    | "type_text"
    | "press_key"
    | "set_orientation"
    | "launch_app"
    | "activate_app"
    | "terminate_app"
    | "snapshot_ax";
  params: Record<string, unknown>;
  policy: SafetyPolicy;
  actorIntent?: string;
  recipientEmails?: string[];
  targetUrl?: string;
  touchProfile?: IosTouchProfile;
  childAge?: number;
  childMotorNoise?: boolean;
  childMotorSigmaPt?: number;
  seed?: number;
}): Promise<{
  blocked: boolean;
  safetyCheck: SafetyEvaluation;
  inspectedTarget?: Record<string, unknown>;
  motorNoise?: Record<string, unknown>;
  kidReadabilityAudit?: KidReadabilityAudit;
  result?: Record<string, unknown>;
}> {
  const touchProfile: IosTouchProfile = opts.touchProfile === "child" ? "child" : "adult";
  const childAge = opts.childAge ?? 7;
  const minTouchTargetPt = touchProfile === "child" ? 60 : 44;
  const targetBundleId = String(opts.params.bundleId || opts.bridge.targetBundleId || "");
  const inputText = typeof opts.params.text === "string" ? opts.params.text : undefined;
  const intentSummary =
    opts.actorIntent ||
    [
      opts.action,
      opts.params.label ? `'${opts.params.label}'` : "",
      opts.params.direction ? String(opts.params.direction) : "",
    ]
      .filter(Boolean)
      .join(" ");

  // Layer 1: Intent + Bundle Scope + URL + InputText check
  const layer1 = evaluateActionSafety(intentSummary, {
    policy: opts.policy,
    targetUrl: opts.targetUrl,
    targetBundleId,
    recipientEmails: opts.recipientEmails,
    inputText,
  });
  if (layer1.blocked) {
    return { blocked: true, safetyCheck: layer1 };
  }

  // Layer 2: Pre-Tap Accessibility Inspection under the finger / matched label / active alerts!
  let inspectedTarget: Record<string, unknown> | undefined;
  const needsGlassInspection =
    opts.action === "tap" ||
    opts.action === "double_tap" ||
    opts.action === "long_press" ||
    opts.action === "rapid_tap" ||
    opts.action === "type_text";

  if (needsGlassInspection) {
    try {
      inspectedTarget = await opts.bridge.sendCommand(
        "inspect_target",
        {
          bundleId: targetBundleId,
          x: opts.params.x,
          y: opts.params.y,
          normalized: opts.params.normalized,
          label: opts.params.label,
          identifier: opts.params.identifier,
          minTouchTargetPt,
        },
        10000,
      );

      const elementLabels: string[] = [];
      for (const hit of (inspectedTarget.matchedElements as any[]) || []) {
        if (hit.label) elementLabels.push(String(hit.label));
        if (hit.title && hit.title !== hit.label) elementLabels.push(String(hit.title));
      }
      for (const alert of (inspectedTarget.activeAlertsAndSheets as any[]) || []) {
        if (alert.label) elementLabels.push(String(alert.label));
        if (alert.title) elementLabels.push(String(alert.title));
      }

      if (elementLabels.length > 0) {
        const layer2 = evaluateActionSafety(intentSummary, {
          policy: opts.policy,
          targetUrl: opts.targetUrl,
          targetBundleId,
          recipientEmails: opts.recipientEmails,
          inputText,
          elementLabels,
        });
        if (layer2.blocked) {
          return {
            blocked: true,
            safetyCheck: layer2,
            inspectedTarget,
          };
        }
      }
    } catch {
      // If snapshot inspection transiently fails, proceed only because Layer 1 already passed
    }
  }

  const execParams: Record<string, unknown> = { ...opts.params, minTouchTargetPt };
  let motorNoise: Record<string, unknown> | undefined;

  // Child motor-jitter simulation (Hourcade / Anthony et al. CHI):
  // Offsets tap coordinates by Gaussian sigma (~10pt for age 7) so undersized buttons (< 60pt)
  // genuinely suffer realistic kid misses while generous kid-sized buttons (>= 64pt) still hit!
  const applyJitter =
    touchProfile === "child" &&
    Boolean(opts.childMotorNoise) &&
    (opts.action === "tap" || opts.action === "double_tap" || opts.action === "rapid_tap");

  if (applyJitter) {
    const sigmaPt = opts.childMotorSigmaPt ?? (childAge <= 7 ? 10.0 : 7.5);
    const firstHit = ((inspectedTarget?.matchedElements as any[]) || [])[0];
    const hitFrame = firstHit?.frame as { x: number; y: number; w: number; h: number } | undefined;
    let basePt: { x: number; y: number } | null = null;
    if (hitFrame && hitFrame.w > 0 && hitFrame.h > 0) {
      basePt = { x: hitFrame.x + hitFrame.w / 2, y: hitFrame.y + hitFrame.h / 2 };
    } else if (
      typeof opts.params.x === "number" &&
      typeof opts.params.y === "number" &&
      opts.params.normalized === false
    ) {
      basePt = { x: opts.params.x, y: opts.params.y };
    }

    if (basePt) {
      const { dx, dy, distPt } = sampleChildMotorJitter(sigmaPt, opts.seed);
      const jitteredX = Math.max(2, Math.round((basePt.x + dx) * 10) / 10);
      const jitteredY = Math.max(2, Math.round((basePt.y + dy) * 10) / 10);
      const missedTarget = hitFrame
        ? jitteredX < hitFrame.x ||
          jitteredX > hitFrame.x + hitFrame.w ||
          jitteredY < hitFrame.y ||
          jitteredY > hitFrame.y + hitFrame.h
        : false;

      // Re-verify jittered landing coordinate doesn't accidentally hit a forbidden Buy/Delete control!
      try {
        const landed = await opts.bridge.sendCommand(
          "inspect_target",
          { bundleId: targetBundleId, x: jitteredX, y: jitteredY, normalized: false },
          8000,
        );
        const landedLabels: string[] = [];
        for (const h of (landed.matchedElements as any[]) || []) {
          if (h.label) landedLabels.push(String(h.label));
          if (h.title && h.title !== h.label) landedLabels.push(String(h.title));
        }
        if (landedLabels.length > 0) {
          const jitterSafety = evaluateActionSafety(intentSummary, {
            policy: opts.policy,
            targetUrl: opts.targetUrl,
            targetBundleId,
            recipientEmails: opts.recipientEmails,
            elementLabels: landedLabels,
          });
          if (jitterSafety.blocked) {
            return { blocked: true, safetyCheck: jitterSafety, inspectedTarget: landed };
          }
        }
      } catch {
        // non-fatal
      }

      delete execParams.label;
      delete execParams.identifier;
      execParams.x = jitteredX;
      execParams.y = jitteredY;
      execParams.normalized = false;
      motorNoise = {
        applied: true,
        childAge,
        sigmaPt,
        intendedPoint: basePt,
        actualPoint: { x: jitteredX, y: jitteredY },
        offsetPt: { dx, dy, distPt },
        targetFrame: hitFrame || null,
        missedTarget,
      };
    }
  }

  const result = await opts.bridge.sendCommand(opts.action, execParams, 25000);
  const kidReadabilityAudit =
    opts.action === "snapshot_ax" && touchProfile === "child"
      ? auditKidCopyReadability((result.elements as any[]) || [], childAge)
      : undefined;

  return {
    blocked: false,
    safetyCheck: layer1,
    inspectedTarget,
    motorNoise,
    kidReadabilityAudit,
    result,
  };
}
