import {
  App,
  applyDocumentTheme,
  applyHostFonts,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";

type TabId = "mirror" | "findings" | "wayfinding" | "ab";
type CategoryFilter = "all" | "ui_navigation" | "copywriting" | "features" | "workflow";

interface DashboardState {
  activeSessionFile: string | null;
  sessions: Array<{
    sessionFile: string;
    preset: string;
    persona: string;
    targetUrl: string;
    updatedAt: string;
  }>;
  daemon: {
    running: boolean;
    endpoint: string;
    engine: string;
    modelId?: string;
    adapterPath?: string | null;
    modelLoaded?: boolean;
    sitAlignEnabled?: boolean;
    hint?: string;
  };
  session: any | null;
  personaMemory: string;
  abReportMarkdown: string;
  latestScreenshot: { path: string; dataUri: string } | null;
}

const app = new App({ name: "Customer Simulator Mirror", version: "4.4.0" }, {});

let currentTab: TabId = "mirror";
let currentCategoryFilter: CategoryFilter = "all";
let currentState: DashboardState | null = null;
let selectedSessionFile: string | undefined;
let canSendMessage = false;
let busyMessage = "";

function esc(val: unknown): string {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function severityClass(sev: string): string {
  if (sev === "blocker" || sev === "high") return "danger";
  if (sev === "medium") return "warn";
  if (sev === "info") return "info";
  return "";
}

async function refreshState(sessionFile?: string) {
  try {
    const res = await app.callServerTool({
      name: "cs_app_get_state",
      arguments: sessionFile ? { sessionFile } : {},
    });
    if (res?.structuredContent) {
      currentState = res.structuredContent as unknown as DashboardState;
      selectedSessionFile = currentState.activeSessionFile || undefined;
    }
  } catch (err) {
    busyMessage = `Refresh error: ${String(err)}`;
  }
  render();
}

async function controlDaemon(action: "start" | "warmup") {
  busyMessage = action === "start" ? "Starting local MLX CustomerVLM daemon…" : "Warming up MLX weights…";
  render();
  try {
    await app.callServerTool({
      name: "cs_app_control_daemon",
      arguments: { action },
    });
  } finally {
    busyMessage = "";
    await refreshState(selectedSessionFile);
  }
}

async function sendInterviewQuestion(question: string) {
  const q = question.trim();
  if (!q || !canSendMessage) return;
  const persona = currentState?.session?.persona || "the simulated customer";
  await app.sendMessage({
    role: "user",
    content: [
      {
        type: "text",
        text: `[One-Way Mirror Interview -> ${persona}]: ${q}`,
      },
    ],
  });
}

function renderMirrorView(s: any, st: DashboardState): string {
  const m = s.meters || {};
  const frust = m.taskFrustration ?? 0;
  const thresh = m.frustrationThreshold ?? 75;
  const trust = m.trust ?? 80;
  const value = m.perceivedValue ?? 50;
  const notes: any[] = Array.isArray(s.notes) ? s.notes : [];
  const latest = notes[notes.length - 1];
  const missions: any[] = Array.isArray(s.missions) ? s.missions : [];
  const activeMission = missions[missions.length - 1];
  const realismWarnings = notes.reduce(
    (acc, n) => acc + (Array.isArray(n.quoteWarnings) ? n.quoteWarnings.length : 0),
    0,
  );
  const mentalModels = notes.filter((n) => n.type === "mental_model");
  const workarounds = notes.filter((n) => n.type === "workaround");
  const telemetryNotes = notes.filter((n) => n.actual || n.latencyMs);

  const frustColor = frust >= thresh ? "var(--danger)" : frust >= thresh * 0.65 ? "var(--warn)" : "var(--accent)";
  const trustColor = trust <= 25 ? "var(--danger)" : trust <= 55 ? "var(--warn)" : "var(--ok)";
  const valColor = value >= 65 ? "var(--ok)" : value >= 40 ? "var(--accent)" : "var(--warn)";

  return `
    <div class="mirror-grid">
      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">Inside the Room · Blindfolded Customer Actor</span>
          <span class="pill info">${esc(s.viewport || "1440x900")}</span>
        </div>

        <div class="meters">
          <div class="meter">
            <div class="meter-label">Task Frustration (Abandon &ge; ${thresh})</div>
            <div class="meter-val" style="color:${frustColor}">${frust} / ${thresh}</div>
            <div class="bar"><div class="bar-fill" style="width:${Math.min(100, Math.round((frust / Math.max(1, thresh)) * 100))}%;background:${frustColor}"></div></div>
          </div>
          <div class="meter">
            <div class="meter-label">Cumulative Trust (Churn &le; 25)</div>
            <div class="meter-val" style="color:${trustColor}">${trust} / 100</div>
            <div class="bar"><div class="bar-fill" style="width:${trust}%;background:${trustColor}"></div></div>
          </div>
          <div class="meter">
            <div class="meter-label">Perceived Value</div>
            <div class="meter-val" style="color:${valColor}">${value} / 100</div>
            <div class="bar"><div class="bar-fill" style="width:${value}%;background:${valColor}"></div></div>
          </div>
        </div>

        ${
          activeMission
            ? `<div class="card"><div class="card-head"><strong>Mission: ${esc(activeMission.title)}</strong><span class="pill">${esc(activeMission.urgency)}</span></div><div class="dim">${esc(activeMission.goal)}</div></div>`
            : ""
        }

        <div class="screenshot-box">
          ${
            st.latestScreenshot?.dataUri
              ? `<img src="${st.latestScreenshot.dataUri}" alt="Current customer viewport" />`
              : `<div class="dim">No viewport screenshot captured yet</div>`
          }
        </div>

        ${
          latest
            ? `<div class="quote-bubble">
                ${latest.latentState ? `<div class="latent">Latent state: ${esc(latest.latentState)}</div>` : ""}
                <div>"${esc(latest.quote)}"</div>
               </div>`
            : `<div class="dim">Waiting for Actor's first reaction…</div>`
        }

        ${
          canSendMessage
            ? `<form id="interviewForm" class="interview-bar">
                <input id="interviewInput" type="text" placeholder="Ask ${esc(s.persona.split("—")[0].trim())} a follow-up in-character…" />
                <button type="submit" class="primary">Ask</button>
               </form>`
            : ""
        }
      </div>

      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">Behind the Mirror · Silent Observer Telemetry</span>
          <span class="pill ${realismWarnings === 0 ? "ok" : "warn"}">Realism Warnings: ${realismWarnings}</span>
        </div>

        <div class="card">
          <div class="card-head">
            <strong>Mental-Model Probes (${mentalModels.length}) & Workarounds (${workarounds.length})</strong>
            <span class="mono dim">${notes.length} notes logged</span>
          </div>
          ${
            mentalModels.length === 0 && workarounds.length === 0
              ? `<div class="dim">No mental-model probes or workarounds logged yet.</div>`
              : [...mentalModels, ...workarounds]
                  .slice(-4)
                  .map(
                    (item) => `<div style="margin-top:6px;padding-top:6px;border-top:1px solid var(--border)">
                      <span class="pill ${severityClass(item.severity)}">${esc(item.id)}</span>
                      <strong>${esc(item.area)}</strong>: ${esc(item.assumed || item.summary)}
                    </div>`,
                  )
                  .join("")
          }
        </div>

        <div class="panel-title" style="margin-top:4px">Live Observer Stream (Hidden From Actor)</div>
        <div class="list">
          ${
            notes.length === 0
              ? `<div class="empty">Observer stream is empty. Start a mission to populate live telemetry.</div>`
              : [...notes]
                  .reverse()
                  .slice(0, 20)
                  .map(
                    (n) => `<div class="card">
                      <div class="card-head">
                        <span><span class="pill ${severityClass(n.severity)}">${esc(n.id)}</span> <strong>${esc(n.area)}</strong></span>
                        <span class="mono dim">${n.latencyMs ? `${n.latencyMs}ms` : esc(n.type)}</span>
                      </div>
                      <div>${esc(n.summary)}</div>
                      ${n.actual ? `<div class="mono dim" style="margin-top:4px">${esc(n.actual)}</div>` : ""}
                      ${
                        Array.isArray(n.quoteWarnings) && n.quoteWarnings.length
                          ? `<div style="color:var(--warn);font-size:11px;margin-top:4px">Realism lint: ${esc(n.quoteWarnings.join("; "))}</div>`
                          : ""
                      }
                    </div>`,
                  )
                  .join("")
          }
        </div>
        ${
          telemetryNotes.length > 0
            ? `<div class="mono dim">Captured ${telemetryNotes.length} event(s) with hidden telemetry / latency</div>`
            : ""
        }
      </div>
    </div>
  `;
}

function inferCategory(n: any): CategoryFilter | "" {
  if (n?.feedbackCategory) return n.feedbackCategory as CategoryFilter;
  switch (n?.type) {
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

function categoryBadge(cat: string): string {
  switch (cat) {
    case "ui_navigation":
      return "A · UI & Nav";
    case "copywriting":
      return "B · Copywriting";
    case "features":
      return "C · Features";
    case "workflow":
      return "D · Workflow";
    default:
      return cat || "General";
  }
}

function renderFindingsView(s: any): string {
  const allNotes: any[] = (s.notes || []).filter((n: any) => n.type !== "thought");
  if (allNotes.length === 0) return `<div class="empty">No findings recorded yet.</div>`;

  const counts = {
    all: allNotes.length,
    ui_navigation: allNotes.filter((n) => inferCategory(n) === "ui_navigation").length,
    copywriting: allNotes.filter((n) => inferCategory(n) === "copywriting").length,
    features: allNotes.filter((n) => inferCategory(n) === "features").length,
    workflow: allNotes.filter((n) => inferCategory(n) === "workflow" || Boolean(n.clicked || n.expectedOutcome || n.gotOutcome)).length,
  };

  const filtered =
    currentCategoryFilter === "all"
      ? allNotes
      : currentCategoryFilter === "workflow"
        ? allNotes.filter((n) => inferCategory(n) === "workflow" || Boolean(n.clicked || n.expectedOutcome || n.gotOutcome))
        : allNotes.filter((n) => inferCategory(n) === currentCategoryFilter);

  const filterBar = `
    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px">
      <button class="cat-pill ${currentCategoryFilter === "all" ? "active" : ""}" data-cat="all">All (${counts.all})</button>
      <button class="cat-pill ${currentCategoryFilter === "ui_navigation" ? "active" : ""}" data-cat="ui_navigation">A · UI &amp; Navigation (${counts.ui_navigation})</button>
      <button class="cat-pill ${currentCategoryFilter === "copywriting" ? "active" : ""}" data-cat="copywriting">B · Copywriting (${counts.copywriting})</button>
      <button class="cat-pill ${currentCategoryFilter === "features" ? "active" : ""}" data-cat="features">C · Features (${counts.features})</button>
      <button class="cat-pill ${currentCategoryFilter === "workflow" ? "active" : ""}" data-cat="workflow">D · Workflow X&rarr;Y&rarr;Z (${counts.workflow})</button>
    </div>
  `;

  if (currentCategoryFilter === "workflow") {
    return `
      <div class="panel">
        <div class="panel-header"><span class="panel-title">Category D · Workflow &amp; Expectation Mismatches (Clicked X &rarr; Expected Y &rarr; Got Z)</span></div>
        ${filterBar}
        ${
          filtered.length === 0
            ? `<div class="empty">No workflow mismatches recorded yet.</div>`
            : `<table>
                <thead><tr><th>ID</th><th>Severity</th><th>Where (Location)</th><th>Clicked (X)</th><th>Expected (Y)</th><th>Got Instead (Z)</th><th>Customer Quote</th></tr></thead>
                <tbody>
                  ${filtered
                    .map(
                      (n) => `<tr>
                        <td class="mono">${esc(n.id)}</td>
                        <td><span class="pill ${severityClass(n.severity)}">${esc(n.severity)}</span></td>
                        <td>${esc(n.location || n.area)}${n.url ? `<div class="mono dim">${esc(n.url)}</div>` : ""}</td>
                        <td><strong>${esc(n.clicked || n.repro || n.area)}</strong></td>
                        <td>${esc(n.expectedOutcome || n.assumed || n.expected || "—")}</td>
                        <td>${esc(n.gotOutcome || n.reality || n.actual || n.summary)}</td>
                        <td class="dim">"${esc(n.quote)}"</td>
                      </tr>`,
                    )
                    .join("")}
                </tbody>
              </table>`
        }
      </div>
    `;
  }

  return `
    <div class="panel">
      <div class="panel-header"><span class="panel-title">Structured Feedback Findings (${filtered.length} of ${allNotes.length})</span></div>
      ${filterBar}
      ${
        filtered.length === 0
          ? `<div class="empty">No findings in this category yet.</div>`
          : `<table>
              <thead><tr><th>ID</th><th>Category</th><th>Severity</th><th>Location</th><th>Diagnosis &amp; Details</th><th>Customer Quote</th></tr></thead>
              <tbody>
                ${filtered
                  .map((n) => {
                    const cat = inferCategory(n);
                    const details: string[] = [esc(n.summary)];
                    if (n.clicked || n.expectedOutcome || n.gotOutcome) {
                      details.push(
                        `<div class="mono" style="margin-top:4px;font-size:11px">Clicked: ${esc(n.clicked || n.area)} &rarr; Expected: ${esc(n.expectedOutcome || n.assumed || "—")} &rarr; Got: ${esc(n.gotOutcome || n.reality || "—")}</div>`,
                      );
                    }
                    if (n.copyExcerpt || n.understood) {
                      details.push(
                        `<div class="mono dim" style="margin-top:4px;font-size:11px">Copy: "${esc(n.copyExcerpt || n.area)}" · Understood: ${esc((n.understood || "no").toUpperCase())}</div>`,
                      );
                    }
                    if (n.missingFeature) {
                      details.push(
                        `<div class="mono dim" style="margin-top:4px;font-size:11px">${esc((n.featureStatus || "missing").toUpperCase())}: ${esc(n.missingFeature)}${n.whereLooked ? ` (looked: ${esc(n.whereLooked)})` : ""}</div>`,
                      );
                    }
                    return `<tr>
                      <td class="mono">${esc(n.id)}</td>
                      <td><span class="pill">${esc(categoryBadge(cat))}</span></td>
                      <td><span class="pill ${severityClass(n.severity)}">${esc(n.severity)}</span></td>
                      <td>${esc(n.location || n.area)}${n.url ? `<div class="mono dim">${esc(n.url)}</div>` : ""}</td>
                      <td>${details.join("")}</td>
                      <td class="dim">"${esc(n.quote)}"</td>
                    </tr>`;
                  })
                  .join("")}
              </tbody>
            </table>`
      }
    </div>
  `;
}

function renderWayfindingView(s: any): string {
  const turns: any[] = s.turns || [];
  const scores = s.scores;
  return `
    <div class="mirror-grid">
      <div class="panel">
        <div class="panel-header"><span class="panel-title">Wayfinding, Wrong Turns & Post-Task SEQ</span></div>
        ${
          turns.length === 0
            ? `<div class="empty">No task turns logged yet.</div>`
            : `<table>
                <thead><tr><th>Task</th><th>First Guess</th><th>Wrong Turns</th><th>SEQ</th><th>Outcome</th></tr></thead>
                <tbody>
                  ${turns
                    .map(
                      (t) => `<tr>
                        <td>${esc(t.task)}</td>
                        <td class="dim">${esc(t.firstGuess)}</td>
                        <td class="mono">${esc(t.wrongTurns)}</td>
                        <td class="mono">${t.seq ?? "—"} / 7</td>
                        <td><span class="pill">${esc(t.outcome)}</span></td>
                      </tr>`,
                    )
                    .join("")}
                </tbody>
              </table>`
        }
      </div>
      <div class="panel">
        <div class="panel-header"><span class="panel-title">Computed 10-Item SUS & Verdict</span></div>
        ${
          scores
            ? `<div class="meters">
                <div class="meter"><div class="meter-label">Computed SUS</div><div class="meter-val">${esc(scores.sus ?? "N/A")} / 100</div><div class="dim mono">${esc(scores.susMethod)}</div></div>
                <div class="meter"><div class="meter-label">Avg Post-Task SEQ</div><div class="meter-val">${esc(scores.avgSeq ?? "N/A")} / 7</div></div>
                <div class="meter"><div class="meter-label">Would Switch/Pay</div><div class="meter-val">${esc(scores.wouldBuy)}</div></div>
              </div>
              ${scores.valueVsHassle ? `<div class="card"><strong>Value vs. Hassle:</strong> "${esc(scores.valueVsHassle)}"</div>` : ""}
              <div class="quote-bubble">"${esc(scores.verdict)}"</div>`
            : `<div class="empty">Final SUS & scores not recorded yet.</div>`
        }
      </div>
    </div>
  `;
}

function renderAbView(st: DashboardState): string {
  if (!st.abReportMarkdown) {
    return `<div class="empty">No Blinded A/B comparison generated yet. Run <code>/customer-simulator ab-test</code> or <code>cs_compare_ab</code> to diff Variant A vs. Variant B.</div>`;
  }
  return `
    <div class="panel">
      <div class="panel-header"><span class="panel-title">Blinded A/B Comparison Report</span></div>
      <pre class="md">${esc(st.abReportMarkdown)}</pre>
    </div>
  `;
}

function render() {
  const root = document.getElementById("root");
  if (!root) return;
  if (!currentState) {
    root.innerHTML = `<div class="empty">Loading One-Way Mirror state…</div>`;
    return;
  }

  const d = currentState.daemon;
  const enginePill = d.running
    ? `<span class="pill ok">MLX CustomerVLM · ${esc(d.modelId || "ready")}${d.sitAlignEnabled ? " · SITAlign" : ""}</span>`
    : `<span class="pill warn">Isolated Subagent Fallback (MLX offline)</span>`;

  const ios = currentState.session?.iosTarget;
  const iosPill =
    currentState.session?.driver === "ios-simulator" || ios?.bundleId
      ? `<span class="pill info">iOS Touch · ${esc(ios?.deviceName || "Xcode Simulator")}${ios?.bundleId ? ` · ${esc(ios.bundleId)}` : ""}</span>`
      : "";
  const kidsPill =
    currentState.session?.touchProfile === "child" || currentState.session?.preset === "kids-ipad"
      ? `<span class="pill warn">Kids Mode · Age ${esc(currentState.session?.childAge ?? 7)} · 60pt Floor</span>`
      : "";

  const sp = currentState.session?.safetyPolicy;
  const safetyBlocks: any[] = Array.isArray(currentState.session?.safetyEvents) ? currentState.session.safetyEvents : [];
  const emailTag =
    sp?.allowEmail && Array.isArray(sp?.approvedEmails) && sp.approvedEmails.length > 0
      ? `Email: ${sp.approvedEmails.length} approved`
      : "No Email";
  const safetyPill = currentState.session
    ? `<span class="pill ${safetyBlocks.length > 0 ? "warn" : "ok"}" title="Hard fail-closed safety guardrails active">Safety Lock: ${esc(emailTag)} · No Pay · No Delete · No Code${safetyBlocks.length > 0 ? ` · ${safetyBlocks.length} blocked` : ""}</span>`
    : `<span class="pill ok">Safety Lock Ready (No Email · No Pay · No Delete · No Code)</span>`;

  const sessionOpts = currentState.sessions
    .map(
      (s) =>
        `<option value="${esc(s.sessionFile)}" ${s.sessionFile === currentState?.activeSessionFile ? "selected" : ""}>${esc(s.preset)} · ${esc(s.persona.slice(0, 32))}</option>`,
    )
    .join("");

  let bodyHtml = "";
  if (!currentState.session) {
    bodyHtml = `
      <div class="empty">
        <h3>No Active Customer Simulation Session Yet</h3>
        <p>Ask Gemini: <code>Run /customer-simulator feedback-audit on https://your-app.com</code> or <code>Run /customer-simulator ios-app on my Xcode Simulator</code></p>
        ${d.hint ? `<p class="mono dim">${esc(d.hint)}</p>` : ""}
      </div>
    `;
  } else if (currentTab === "mirror") {
    bodyHtml = renderMirrorView(currentState.session, currentState);
  } else if (currentTab === "findings") {
    bodyHtml = renderFindingsView(currentState.session);
  } else if (currentTab === "wayfinding") {
    bodyHtml = renderWayfindingView(currentState.session);
  } else {
    bodyHtml = renderAbView(currentState);
  }

  root.innerHTML = `
    <div class="topbar">
      <div class="brand">
        <span>Customer Simulator · One-Way Mirror</span>
        ${enginePill}
        ${iosPill}
        ${kidsPill}
        ${safetyPill}
      </div>
      <div class="controls">
        ${currentState.sessions.length ? `<select id="sessionSelect">${sessionOpts}</select>` : ""}
        ${
          !d.running
            ? `<button id="startDaemonBtn">Start Local MLX</button>`
            : !d.modelLoaded
              ? `<button id="warmupBtn">Warm Up Weights</button>`
              : ""
        }
        <button id="refreshBtn">Refresh</button>
      </div>
    </div>
    ${busyMessage ? `<div class="pill info">${esc(busyMessage)}</div>` : ""}
    <div class="tabs">
      <button class="tab ${currentTab === "mirror" ? "active" : ""}" data-tab="mirror">One-Way Mirror</button>
      <button class="tab ${currentTab === "findings" ? "active" : ""}" data-tab="findings">Findings</button>
      <button class="tab ${currentTab === "wayfinding" ? "active" : ""}" data-tab="wayfinding">Wayfinding & SUS</button>
      <button class="tab ${currentTab === "ab" ? "active" : ""}" data-tab="ab">A/B Diff</button>
    </div>
    ${bodyHtml}
  `;

  root.querySelectorAll<HTMLButtonElement>(".tab").forEach((btn) => {
    btn.onclick = () => {
      currentTab = (btn.dataset.tab as TabId) || "mirror";
      render();
    };
  });

  root.querySelectorAll<HTMLButtonElement>(".cat-pill").forEach((btn) => {
    btn.onclick = () => {
      currentCategoryFilter = (btn.dataset.cat as CategoryFilter) || "all";
      render();
    };
  });

  const sel = document.getElementById("sessionSelect") as HTMLSelectElement | null;
  if (sel) {
    sel.onchange = () => {
      selectedSessionFile = sel.value;
      void refreshState(selectedSessionFile);
    };
  }
  const refBtn = document.getElementById("refreshBtn");
  if (refBtn) refBtn.onclick = () => void refreshState(selectedSessionFile);
  const startBtn = document.getElementById("startDaemonBtn");
  if (startBtn) startBtn.onclick = () => void controlDaemon("start");
  const warmBtn = document.getElementById("warmupBtn");
  if (warmBtn) warmBtn.onclick = () => void controlDaemon("warmup");

  const form = document.getElementById("interviewForm") as HTMLFormElement | null;
  if (form) {
    form.onsubmit = (e) => {
      e.preventDefault();
      const input = document.getElementById("interviewInput") as HTMLInputElement | null;
      if (input && input.value.trim()) {
        const val = input.value;
        input.value = "";
        void sendInterviewQuestion(val);
      }
    };
  }
}

// Register handlers BEFORE connect() per MCP Apps spec
app.ontoolinput = () => {
  busyMessage = "Updating One-Way Mirror…";
  render();
};

app.ontoolresult = (result) => {
  busyMessage = "";
  const sc = result?.structuredContent as { activeSessionFile?: string; initialTab?: TabId } | undefined;
  if (sc?.initialTab) currentTab = sc.initialTab;
  if (sc?.activeSessionFile) selectedSessionFile = sc.activeSessionFile;
  void refreshState(selectedSessionFile);
};

app.onhostcontextchanged = (ctx) => {
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
  if (ctx.styles?.css?.fonts) applyHostFonts(ctx.styles.css.fonts);
};

async function boot() {
  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
  if (ctx?.styles?.css?.fonts) applyHostFonts(ctx.styles.css.fonts);
  const caps = app.getHostCapabilities() as Record<string, unknown> | undefined;
  canSendMessage = Boolean(caps?.message);
  await refreshState(selectedSessionFile);
}

void boot();
