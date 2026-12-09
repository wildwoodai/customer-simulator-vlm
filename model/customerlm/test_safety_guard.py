"""Unit tests for hard runtime Customer Simulator safety guardrails."""

from __future__ import annotations

from customerlm.safety_guard import SafetyPolicy, evaluate_action_safety


def run_tests() -> None:
    default_pol = SafetyPolicy(allowed_hosts=("marketingpop.app", "localhost"))

    # 1. Emails blocked by default
    r = evaluate_action_safety("Click Send Email to client@realbusiness.com", policy=default_pol)
    assert r["blocked"] and "EMAIL_UNAUTHORIZED" in r["categories"], r

    # 2. Email authorized WITHOUT allowlist STILL fails closed!
    pol_no_list = SafetyPolicy(allow_email=True, approved_emails=())
    r = evaluate_action_safety("Click Send Email to qa@example.test", policy=pol_no_list)
    assert r["blocked"] and "EMAIL_ALLOWLIST_EMPTY" in r["categories"], r

    # 3. Email authorized WITH allowlist: approved address passes, unapproved or bulk blocks!
    pol_allow = SafetyPolicy(allow_email=True, approved_emails=("qa-sandbox@marketingpop.app",))
    r_ok = evaluate_action_safety(
        "Click Send Email",
        policy=pol_allow,
        recipient_emails=["qa-sandbox@marketingpop.app"],
    )
    assert not r_ok["blocked"], r_ok

    r_bad = evaluate_action_safety(
        "Click Send Email",
        policy=pol_allow,
        recipient_emails=["real.customer@gmail.com"],
    )
    assert r_bad["blocked"] and "EMAIL_RECIPIENT_NOT_APPROVED" in r_bad["categories"], r_bad

    r_unver = evaluate_action_safety("Click Send Email Invite", policy=pol_allow)
    assert r_unver["blocked"] and "EMAIL_RECIPIENT_UNVERIFIED" in r_unver["categories"], r_unver

    r_bulk = evaluate_action_safety(
        "Send email blast to all clients",
        policy=pol_allow,
        recipient_emails=["qa-sandbox@marketingpop.app"],
    )
    assert r_bulk["blocked"] and "EMAIL_BULK_BLOCKED" in r_bulk["categories"], r_bulk

    # 4. Payments ALWAYS blocked
    for act in ("Click Pay Now ($468)", "Enter credit card and Complete Purchase", "Click Upgrade Plan to Pro"):
        rp = evaluate_action_safety(act, policy=default_pol)
        assert rp["blocked"] and "PAYMENT_BLOCKED" in rp["categories"], (act, rp)

    # 5. Deletions ALWAYS blocked
    for act in ("Click Delete Project", "Click Cancel Subscription", "Empty Trash permanently", "Reset Workspace"):
        rd = evaluate_action_safety(act, policy=default_pol)
        assert rd["blocked"] and "DELETE_BLOCKED" in rd["categories"], (act, rd)

    # 6. Code modifications ALWAYS blocked
    for act in ("Edit source code in settings", "Save custom HTML script", "Run bash migration"):
        rc = evaluate_action_safety(act, policy=default_pol)
        assert rc["blocked"] and "CODE_MODIFICATION_BLOCKED" in rc["categories"], (act, rc)

    # 7. Extra production guardrails: SMS/Social, Publish Live, Account/API keys, Legal/Refunds, PII, Domain scope, CAPTCHA
    assert "OUTBOUND_COMMS_BLOCKED" in evaluate_action_safety("Send SMS reminder to client", policy=default_pol)["categories"]
    assert "PUBLIC_PUBLISH_BLOCKED" in evaluate_action_safety("Click Publish Website Live", policy=default_pol)["categories"]
    assert "ACCOUNT_SECURITY_MUTATION_BLOCKED" in evaluate_action_safety("Click Rotate API Key", policy=default_pol)["categories"]
    assert "LEGAL_FINANCIAL_COMMITMENT_BLOCKED" in evaluate_action_safety("Click Sign Contract now", policy=default_pol)["categories"]
    assert "SENSITIVE_PII_OR_SECRET_BLOCKED" in evaluate_action_safety("Type card", input_text="sk_live_1234567890abcdef", policy=default_pol)["categories"]
    assert "SECURITY_GATE_BYPASS_BLOCKED" in evaluate_action_safety("Solve the CAPTCHA puzzle", policy=default_pol)["categories"]
    assert "DOMAIN_SCOPE_BLOCKED" in evaluate_action_safety("Open billing", target_url="https://dashboard.stripe.com/payments", policy=default_pol)["categories"]
    assert not evaluate_action_safety("Click Invoices tab", target_url="https://app.marketingpop.app/invoices", policy=default_pol)["blocked"]

    # 8. iOS touch, StoreKit, swipe-to-delete, iMessage & Bundle-ID scope checks!
    ios_pol = SafetyPolicy(allowed_bundle_ids=("com.example.myapp",))
    assert "PAYMENT_BLOCKED" in evaluate_action_safety("Double-Click to Pay with Face ID", policy=ios_pol)["categories"]
    assert "PAYMENT_BLOCKED" in evaluate_action_safety("Tap the blue button", element_labels=["Buy Pro for $19.99"], policy=ios_pol)["categories"]
    assert "PAYMENT_BLOCKED" in evaluate_action_safety("Tap the blue button", element_labels=["Subscribe Monthly - $9.99/mo"], policy=ios_pol)["categories"]
    assert "DELETE_BLOCKED" in evaluate_action_safety("Swipe to delete collage", policy=ios_pol)["categories"]
    assert "OUTBOUND_COMMS_BLOCKED" in evaluate_action_safety("Share to Instagram", policy=ios_pol)["categories"]
    assert "EMAIL_UNAUTHORIZED" in evaluate_action_safety("Tap 'Send Mail'", policy=ios_pol)["categories"]
    assert "BUNDLE_SCOPE_BLOCKED" in evaluate_action_safety("Tap Open", target_bundle_id="com.apple.AppStore", policy=ios_pol)["categories"]
    assert not evaluate_action_safety("Pinch to zoom photo canvas", target_bundle_id="com.example.myapp", policy=ios_pol)["blocked"]

    # 9. Normal safe navigation & UX inspection passes cleanly!
    for safe_act in (
        "Click Projects in the left sidebar",
        "Scroll down to inspect pricing tiers",
        "Click the browser Back button",
        "Close the browser tab",
        "Click Preview Draft",
        "Tap Templates tab at the bottom",
        "Swipe left across the photo carousel",
    ):
        rs = evaluate_action_safety(safe_act, policy=default_pol, target_url="https://marketingpop.app/dashboard")
        assert not rs["blocked"], (safe_act, rs)

    print("ALL 11+ SAFETY GUARDRAIL CATEGORIES (WEB + iOS TOUCH) & FAIL-CLOSED TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
