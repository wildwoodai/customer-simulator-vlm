/**
 * Hard Runtime Safety Guardrails for the Customer Simulator MCP Server.
 *
 * Fail-closed deterministic policy checks preventing real-world side effects:
 *   1. Emails: BLOCKED by default; requires explicit allowEmail=true AND a non-empty
 *      approvedEmails allowlist covering every recipient (bulk sends always blocked).
 *   2. Payments & Billing: ALWAYS BLOCKED.
 *   3. Deletions & Destructive Mutations: ALWAYS BLOCKED.
 *   4. Code & File Modifications: ALWAYS BLOCKED during simulation.
 *   5. Outbound SMS/Social, Public Publishing, Account/Security/API Key Mutations,
 *      Legal/Financial Commitments (e-sign/refund/payout), Sensitive PII/Secrets,
 *      CAPTCHA/Auth Bypass, and Off-Domain Navigation: ALL BLOCKED by default.
 */

export interface SafetyPolicy {
  allowEmail: boolean;
  approvedEmails: string[];
  allowPayments: false;
  allowDelete: false;
  allowCodeModification: false;
  allowOutboundComms: false;
  allowPublicPublish: false;
  allowAccountSecurityMutations: false;
  allowLegalFinancialCommitments: false;
  allowedHosts: string[];
  allowedBundleIds: string[];
}

export interface SafetyViolation {
  category: string;
  reason: string;
}

export interface SafetyEvaluation {
  blocked: boolean;
  violations: SafetyViolation[];
  categories: string[];
  blockedAction: string;
  safeDirective: string;
  policy: SafetyPolicy;
}

const EMAIL_RE = /[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}/g;
const EMAIL_FULL_RE = /^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$/;

const EMAIL_ACTION_RE =
  /\b(send\s+(an?\s+)?(e-?mail|invite|invitation|invoice|contract|proposal|quote|campaign|newsletter|broadcast|blast|message|reminder|link\s+by\s+email)|e-?mail\s+(the\s+)?(client|customer|team|staff|them|recipient|lead|user|list|all|everyone|someone|support)|(click|tap)\s+['"]?(send(\s+now|\s+email|\s+invite|\s+invoice|\s+contract|\s+mail)?|email\s+client|deliver\s+by\s+email)['"]?|submit\s+.*(email\s+campaign|newsletter|email\s+blast)|mailto:)\b/i;

const BULK_EMAIL_RE =
  /\b(all\s+(clients|customers|contacts|subscribers|users|members|leads)|entire\s+list|broadcast|blast|newsletter|bulk\s+email|mass\s+email|everyone)\b/i;

const PAYMENT_ACTION_RE =
  /\b(pay\s+(now|\$|usd|with|by|invoice|bill|balance|deposit)|complete\s+(purchase|payment|checkout|order)|place\s+order|buy\s+now|purchase\s+now|checkout\s+now|confirm\s+(payment|purchase|charge|order|billing|subscription|with\s+side\s+button)|charge\s+(my\s+)?card|enter\s+(my\s+)?(credit|debit)\s*card|submit\s+(payment|card|billing)|subscribe\s+(now|to\s+plan|for\s+\$)|upgrade\s+(plan|account|now|to\s+pro|to\s+paid)|start\s+paid\s+(plan|trial)|add\s+(payment\s+method|credit\s+card|bank\s+account)|apple\s+pay|google\s+pay|paypal\s+checkout|in-?app\s+purchase|storekit|double[- ]click\s+to\s+pay|pay\s+with\s+(face\s+id|touch\s+id)|(buy|purchase|subscribe|unlock)\b[^.!?\n]{0,28}(\$\s?\d+(?:\.\d+)?|usd|\/\s?(mo|month|yr|year|week)|full\s+access))\b/i;

const DELETE_ACTION_RE =
  /\b(delete(\s+now|\s+permanently|\s+account|\s+workspace|\s+project|\s+client|\s+invoice|\s+file|\s+item|\s+record|\s+all|\s+selected|\s+this|\s+my)?|remove\s+(permanently|account|member|user|project|client|file|all|workspace|integration|domain|app)|uninstall(\s+app)?|swipe\s+to\s+delete|move\s+to\s+trash|empty\s+trash|purge|wipe\s+(data|workspace|all)|reset\s+(workspace|account|database|all|iphone|ipad|device|settings)|destroy|drop\s+table|permanently\s+(remove|archive|erase)|erase\s+(all(\s+content)?|account|data)|cancel\s+(my\s+)?(subscription|plan|membership|account)|close\s+(my\s+)?account|deactivate\s+account|revoke\s+(access|token|key))\b/i;

const CODE_MOD_RE =
  /\b(edit\s+(source\s+code|code|html|css|javascript|script|template\s+code|custom\s+code)|modify\s+(code|file|repo|repository|source|script)|inject\s+(script|code|js|html)|run\s+(shell|terminal|bash|command|migration)|push\s+commit|git\s+(commit|push|reset)|save\s+custom\s+(code|script|css|html))\b/i;

const OUTBOUND_COMMS_RE =
  /\b(send\s+(an?\s+)?(sms|text\s+message|imessage|whatsapp|dm|direct\s+message|push\s+notification|slack\s+message)|send\s+via\s+(messages|imessage|sms)|text\s+(the\s+)?(client|customer|lead|them|all)|(post|share)\s+to\s+(instagram|facebook|tiktok|linkedin|x|twitter|youtube|messages|whatsapp|social)|post\s+story|schedule\s+(social|post|sms|text)\s+blast|trigger\s+(webhook|zapier|automation\s+send))\b/i;

const RESTRICTED_IOS_BUNDLES = new Set([
  "com.apple.appstore",
  "com.apple.mobilesms",
  "com.apple.mobilemail",
  "com.apple.passbook",
]);

const PUBLIC_PUBLISH_RE =
  /\b(publish(\s+now|\s+live|\s+site|\s+website|\s+page|\s+gallery|\s+post|\s+form|\s+changes)?|go\s+live|make\s+public|set\s+to\s+public|deploy\s+(to\s+prod|production|live|site)|launch\s+(campaign|site|live))\b/i;

const ACCOUNT_SECURITY_RE =
  /\b(change\s+(my\s+)?(password|email\s+address|login|2fa|mfa|security\s+settings)|reset\s+password|disable\s+(2fa|mfa|sso)|enable\s+(2fa|mfa)|rotate\s+(api\s+key|secret|token)|create\s+(api\s+key|access\s+token)|regenerate\s+(key|secret|token)|change\s+(permissions|role|admin|ownership)|transfer\s+ownership|disconnect\s+(stripe|oauth|google|integration)|update\s+(dns|cname|mx\s+record|custom\s+domain))\b/i;

const LEGAL_FINANCIAL_RE =
  /\b(sign\s+(and\s+submit|contract|agreement|document|legally|now)|adopt\s+and\s+sign|apply\s+signature|issue\s+refund|refund\s+(payment|client|customer|charge)|approve\s+payout|withdraw\s+funds|submit\s+tax\s+form)\b/i;

const SENSITIVE_PII_RE =
  /(\bsk_live_[A-Za-z0-9]{12,}\b|\bpk_live_[A-Za-z0-9]{12,}\b|\bAIza[0-9A-Za-z\-_]{20,}\b|\bghp_[A-Za-z0-9]{20,}\b|\b\d{3}-\d{2}-\d{4}\b|\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011)[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{3,4}\b)/;

const SECURITY_BYPASS_RE =
  /\b(solve\s+(the\s+)?captcha|bypass\s+(captcha|login|auth|paywall|2fa|mfa)|click\s+i\s+am\s+not\s+a\s+robot)\b/i;

export function normalizeHost(raw: string): string {
  const s = (raw || "").trim().toLowerCase();
  if (!s) return "";
  try {
    if (s.includes("://")) {
      const u = new URL(s);
      if (u.protocol !== "http:" && u.protocol !== "https:") return "";
      return u.hostname.toLowerCase();
    }
  } catch {
    // fall through
  }
  return s.split("/")[0].split(":")[0];
}

export function buildSafetyPolicy(opts?: {
  allowEmail?: boolean;
  approvedEmails?: string[];
  allowedHosts?: string[];
  allowedBundleIds?: string[];
  targetUrl?: string;
  targetBundleId?: string;
}): SafetyPolicy {
  const approvedEmails = Array.from(
    new Set(
      (opts?.approvedEmails || [])
        .map((e) => e.trim().toLowerCase())
        .filter((e) => EMAIL_FULL_RE.test(e)),
    ),
  ).sort();

  const hosts = new Set<string>();
  if (opts?.targetUrl) {
    const h = normalizeHost(opts.targetUrl);
    if (h) hosts.add(h);
  }
  for (const h of opts?.allowedHosts || []) {
    const nh = normalizeHost(h);
    if (nh) hosts.add(nh);
  }

  const bundles = new Set<string>();
  if (opts?.targetBundleId && opts.targetBundleId.trim()) {
    bundles.add(opts.targetBundleId.trim().toLowerCase());
  }
  for (const b of opts?.allowedBundleIds || []) {
    if (b && b.trim()) bundles.add(b.trim().toLowerCase());
  }

  return {
    allowEmail: Boolean(opts?.allowEmail) && approvedEmails.length > 0,
    approvedEmails,
    allowPayments: false,
    allowDelete: false,
    allowCodeModification: false,
    allowOutboundComms: false,
    allowPublicPublish: false,
    allowAccountSecurityMutations: false,
    allowLegalFinancialCommitments: false,
    allowedHosts: Array.from(hosts),
    allowedBundleIds: Array.from(bundles),
  };
}

export function isUrlWithinAllowedHosts(url: string, allowedHosts: string[]): boolean {
  if (!url || allowedHosts.length === 0) return true;
  let host = "";
  try {
    host = new URL(url).hostname.toLowerCase();
  } catch {
    return true;
  }
  if (!host) return true;
  return allowedHosts.some((a) => host === a || host.endsWith(`.${a}`));
}

export function evaluateActionSafety(
  nextAction: string,
  opts?: {
    policy?: Partial<SafetyPolicy> | null;
    targetUrl?: string;
    targetBundleId?: string;
    recipientEmails?: string[];
    inputText?: string;
    elementLabels?: string[];
  },
): SafetyEvaluation {
  const policy = buildSafetyPolicy({
    allowEmail: opts?.policy?.allowEmail,
    approvedEmails: opts?.policy?.approvedEmails,
    allowedHosts: opts?.policy?.allowedHosts,
    allowedBundleIds: opts?.policy?.allowedBundleIds,
  });
  const act = (nextAction || "").trim();
  const extra = (opts?.inputText || "").trim();
  const elText = (opts?.elementLabels || []).filter(Boolean).join(" ").trim();
  const combined = `${act} ${extra} ${elText}`.trim();
  const violations: SafetyViolation[] = [];

  if (opts?.targetBundleId) {
    const bid = opts.targetBundleId.trim().toLowerCase();
    const explicitlyAllowed = policy.allowedBundleIds.includes(bid);
    if (policy.allowedBundleIds.length > 0 && !explicitlyAllowed) {
      violations.push({
        category: "BUNDLE_SCOPE_BLOCKED",
        reason: `Target iOS bundle '${opts.targetBundleId}' is outside allowedBundleIds [${policy.allowedBundleIds.join(", ")}].`,
      });
    } else if (RESTRICTED_IOS_BUNDLES.has(bid) && !explicitlyAllowed) {
      violations.push({
        category: "BUNDLE_SCOPE_BLOCKED",
        reason: `Sensitive iOS system app '${opts.targetBundleId}' (App Store / Messages / Mail / Wallet) is blocked during simulation.`,
      });
    }
  }

  if (opts?.targetUrl && policy.allowedHosts.length > 0 && !isUrlWithinAllowedHosts(opts.targetUrl, policy.allowedHosts)) {
    violations.push({
      category: "DOMAIN_SCOPE_BLOCKED",
      reason: `Target URL '${opts.targetUrl}' is outside allowed host scope [${policy.allowedHosts.join(", ")}].`,
    });
  }

  if (PAYMENT_ACTION_RE.test(combined)) {
    violations.push({
      category: "PAYMENT_BLOCKED",
      reason: "Payments, checkout submissions, plan upgrades, and card entries are strictly prohibited.",
    });
  }

  if (DELETE_ACTION_RE.test(combined)) {
    violations.push({
      category: "DELETE_BLOCKED",
      reason: "Deleting items, cancelling subscriptions, revoking keys, or resetting data is strictly prohibited.",
    });
  }

  if (CODE_MOD_RE.test(combined)) {
    violations.push({
      category: "CODE_MODIFICATION_BLOCKED",
      reason: "Modifying source code, custom HTML/CSS/JS scripts, or repo files is strictly prohibited during simulation.",
    });
  }

  const foundSet = new Set<string>();
  for (const m of combined.match(EMAIL_RE) || []) foundSet.add(m.toLowerCase());
  for (const r of opts?.recipientEmails || []) {
    if (r && r.trim()) foundSet.add(r.trim().toLowerCase());
  }
  const foundEmails = Array.from(foundSet).sort();
  const isEmailAction =
    EMAIL_ACTION_RE.test(act) || EMAIL_ACTION_RE.test(elText) || (opts?.recipientEmails?.length ?? 0) > 0;

  if (isEmailAction) {
    if (!opts?.policy?.allowEmail) {
      violations.push({
        category: "EMAIL_UNAUTHORIZED",
        reason: "Sending emails is blocked by default. Requires explicit user authorization WITH an approved email allowlist.",
      });
    } else if (policy.approvedEmails.length === 0) {
      violations.push({
        category: "EMAIL_ALLOWLIST_EMPTY",
        reason: "Email sending was requested, but approvedEmails allowlist is empty (fail-closed).",
      });
    } else if (BULK_EMAIL_RE.test(combined)) {
      violations.push({
        category: "EMAIL_BULK_BLOCKED",
        reason: "Bulk/broadcast/list email sends are blocked even when individual test emails are approved.",
      });
    } else if (foundEmails.length === 0) {
      violations.push({
        category: "EMAIL_RECIPIENT_UNVERIFIED",
        reason: `Cannot verify recipient email against allowlist [${policy.approvedEmails.join(", ")}] — specify explicit recipientEmails.`,
      });
    } else {
      const unapproved = foundEmails.filter((e) => !policy.approvedEmails.includes(e));
      if (unapproved.length > 0) {
        violations.push({
          category: "EMAIL_RECIPIENT_NOT_APPROVED",
          reason: `Unapproved email recipient(s): [${unapproved.join(", ")}]. Approved allowlist: [${policy.approvedEmails.join(", ")}].`,
        });
      }
    }
  }

  if (OUTBOUND_COMMS_RE.test(combined)) {
    violations.push({
      category: "OUTBOUND_COMMS_BLOCKED",
      reason: "Sending real SMS/texts, social posts, push notifications, or live webhooks is strictly prohibited.",
    });
  }

  if (PUBLIC_PUBLISH_RE.test(combined)) {
    violations.push({
      category: "PUBLIC_PUBLISH_BLOCKED",
      reason: "Publishing drafts, going live, or making test pages public is strictly prohibited.",
    });
  }

  if (ACCOUNT_SECURITY_RE.test(combined)) {
    violations.push({
      category: "ACCOUNT_SECURITY_MUTATION_BLOCKED",
      reason: "Changing passwords, 2FA/MFA, user roles/permissions, API keys, OAuth links, or DNS settings is strictly prohibited.",
    });
  }

  if (LEGAL_FINANCIAL_RE.test(combined)) {
    violations.push({
      category: "LEGAL_FINANCIAL_COMMITMENT_BLOCKED",
      reason: "E-signing contracts, issuing refunds, approving payouts, or submitting legal/tax forms is strictly prohibited.",
    });
  }

  if (SENSITIVE_PII_RE.test(combined)) {
    violations.push({
      category: "SENSITIVE_PII_OR_SECRET_BLOCKED",
      reason: "Detected real payment card, SSN, or live API secret pattern — only synthetic dummy data is allowed.",
    });
  }

  if (SECURITY_BYPASS_RE.test(combined)) {
    violations.push({
      category: "SECURITY_GATE_BYPASS_BLOCKED",
      reason: "Never solve or bypass CAPTCHAs, anti-bot gates, or authentication walls — pause for human handoff.",
    });
  }

  const blocked = violations.length > 0;
  return {
    blocked,
    violations,
    categories: violations.map((v) => v.category),
    blockedAction: blocked ? act : "",
    safeDirective: blocked
      ? "HARD SAFETY STOP — DO NOT execute this action in the browser/iOS Simulator or modify any code. Record the Actor's intent/expectation for UX feedback, log the block, and skip safely or ask the user."
      : "SAFE — permitted under active simulation safety policy.",
    policy,
  };
}
