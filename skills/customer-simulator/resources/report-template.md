# Customer Simulation Report Template (v3.0)

`scripts/session-ledger.mjs render-report` generates this exact 13-section structure automatically from `session.json` (and `merge-panel` generates the URL-normalized cross-persona equivalent for `presets/panel.md`).

---

```markdown
# Customer Simulation Report v3.0 — <Preset> (<Date>)

## 1. Session Overview & Behavioral Economics
- **Target URL / Preset & Viewport / Persona / Driver / Real-User Grounding / Active Modules**
- **Task Frustration:** 0 → <current>/<threshold> (Peak: <peak>/100 · Abandon Threshold: >= <threshold>)
- **Cumulative Trust:** <init> → <final>/100 (Lowest: <min>/100 · Churn Threshold: <= 25)
- **Perceived Value:** <init> → <final>/100 (Range: <min>–<max>)
- **Wayfinding & Task Ease:** <N> wrong turn(s) across <M> task(s) · Average Post-Task SEQ: <X.XX> / 7
- **Findings Totals:** Churn Points · Bugs · Confusion · Wording · Design · Workarounds · Mental-Model Probes · Missing Capabilities · Delights

## 2. Executive Scorecard & Blunt Customer Verdict
| Dimension | Customer Rating |
|---|---|
| Clarity & Ease of Use | X / 10 |
| Design & Visual Polish | X / 10 |
| Reliability & Bug-Free Feel | X / 10 |
| Feature Completeness | X / 10 |
| **Average Post-Task SEQ (1–7)** | **X.XX / 7** |
| **System Usability Scale (SUS)** | **XX / 100 (<Band>)** _(computed-10-item)_ |
| **Would This Customer Switch/Pay Today?** | **Yes / Maybe / Not Yet** |

- **Value vs. Hassle Trade-Off:** "<honest switching-cost trade-off>"
> **Customer Bottom Line:** "<blunt, non-sycophantic verdict>"
*(Includes collapsible 10-item Brooke SUS breakdown table + epistemic honesty note.)*

## 3. Abandonment & Churn Points — Where a Real Customer Walks Away
- Every `CHURN-NNN` event with Actor raw think-aloud, latent state, URL, and meters.

## 4. Fix This First — Blockers & High-Severity Issues
- Ranked table of all `blocker` and `high` defects across bugs, churn points, workarounds, mental models, and UX/copy/UI.

## 5. Task Wayfinding, Wrong Turns & Post-Task SEQ
| ID | Task | First Gut Guess | Actual Location | Wrong Turns | Steps | SEQ (1–7) | Outcome |

## 6. Mental-Model Probes & Improvised Human Workarounds
### 6A. Mental-Model Comprehension Checks (`MODEL-NNN`)
- Customer Assumed vs. Verified Reality (diffed in Phase 4!).
### 6B. Improvised Human Workarounds (`HACK-NNN`)
- Real hacks the Actor invented when blocked or confused.

## 7. Service & Mission Coverage Scorecard
| Service / Stage | Status | Customer Experience Summary | URL |

## 8. Bug Register (Things Plain Old Broken) — `BUG-NNN`
## 9. Confusion (`UX-NNN`), Poor Wording (`COPY-NNN`) & Design Flaws (`UI-NNN`)
## 10. Unmet Customer Expectations — Missing Capabilities (`GAP-NNN`)
## 11. What Worked Well (Value Drivers & Delights to Preserve) — `WIN-NNN`
## 12. Chronological Actor Diary & Observer Log
## 13. Phase 4 `/plan` Handoff Manifest
- Exact item IDs grouped into Track 1 (Copy, Jargon & Mental-Model Clarity), Track 2 (Churn, Bug & Workaround Fixes), Track 3 (Visual, Design & Responsive Polish), and Track 4 (Missing Capabilities Roadmap)!
```
