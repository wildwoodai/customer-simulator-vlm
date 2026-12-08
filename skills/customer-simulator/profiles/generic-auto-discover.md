# App Profile: Generic Auto-Discover (Default for Any Web App — v3.0)

Use this profile by default for **any** web application (SaaS, e-commerce, booking tool, marketplace, consumer app, internal portal). Zero app-specific configuration required.

---

## How to Map Any Unknown App Like a Real Customer

1. **For `signup` runs:**
   - Start at the root URL the user provides (e.g., homepage, pricing page, or signup page).
   - Follow ONLY the visible primary CTAs (*Get Started*, *Start Free Trial*, *Sign Up*, *Try Free*, *Create Account*).
   - Let the product itself guide the Actor through account creation, onboarding, and the first workspace screen. If the Actor gets lost trying to figure out where to sign up or what to do next, **that confusion IS the finding!**

2. **For `full-suite` & `return-visit` runs:**
   - Start at the logged-in home / dashboard URL.
   - Read ONLY the visible navigation chrome from screenshots (left sidebar, top navbar, secondary tabs, user profile menu, quick-action `+` button, footer links).
   - Group visible surfaces into **4–6 coherent real-world JTBD Missions** (do NOT robotically click every tab alphabetically!).
   - As the Actor naturally encounters visible sub-tabs (e.g., *Templates*, *Billing*, *Settings*) and generated external links (*Preview*, *Share Link*, *Public Page*), incorporate them organically into missions and test 1–2 client-facing links at `390×844` as **Archetype 3**.

3. **Auto-Pick Starting Behavioral Archetype (Dynamically Adapt Business/Domain to Target App!):**
   - Solo creator / service / agency / everyday SaaS → **Archetype 1 (`Skimmer`, `patience_budget: 70`, `trust: 80`)**
   - B2B / finance / team / compliance / high-ticket SaaS → **Archetype 2 (`Skeptic`, `patience_budget: 65`, `trust: 65`)**
   - Consumer storefront, booking form, or external client portal → **Archetype 3 (`External Client / Consumer`, `patience_budget: 65`, `trust: 70`, `390×844`)**
   - Mobile or split-screen multitasking test → **Archetype 4 (`Impatient Mobile / Split-Screen`, `patience_budget: 55`, `trust: 75`, `390×844` or `768×900`)**
   - Dedicated resilience / edge-case torture pass → **Archetype 5 (`Everyday Breaker`, `patience_budget: 80`, `trust: 75`)**
