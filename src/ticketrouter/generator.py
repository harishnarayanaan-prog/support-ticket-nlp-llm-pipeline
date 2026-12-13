"""Seeded synthetic customer-support ticket generator v2 (140 template groups)."""

import random
from collections import Counter

from ticketrouter.models import (
    CATEGORY_TO_TEAM,
    DatasetMetadata,
    SyntheticTicket,
    TicketCategory,
    TicketPriority,
)

# 20 distinct template groups per category (140 groups total).
# Each template combines shared category-level core vocabulary with varied phrasing.
_CATEGORY_TEMPLATES: dict[TicketCategory, list[tuple[str, str, TicketPriority]]] = {
    TicketCategory.BILLING: [
        ("bill_01_dup", "Billing issue on invoice {oid}: charged twice for {plan} subscription, please refund {amount}.", TicketPriority.HIGH),
        ("bill_02_cancel", "Cancel my {plan} billing subscription before next invoice cycle in {month}.", TicketPriority.MEDIUM),
        ("bill_03_receipt", "Need an updated billing invoice PDF with tax ID for payment {oid}.", TicketPriority.LOW),
        ("bill_04_declined", "Subscription payment failed with error {code} on invoice for {plan}, account {aid}.", TicketPriority.HIGH),
        ("bill_05_prorate", "Upgraded {plan} subscription mid-month; why does our billing invoice show full charge?", TicketPriority.MEDIUM),
        ("bill_06_refund_wait", "Requested a billing refund {days} days ago for invoice {oid}; payment not returned yet.", TicketPriority.MEDIUM),
        ("bill_07_overcharge", "Billing overcharge of {amount} on {plan} plan; invoice {oid} shows extra seats.", TicketPriority.HIGH),
        ("bill_08_vat", "Add our VAT registration to future billing invoices and credit {oid}.", TicketPriority.LOW),
        ("bill_09_annual", "Switch our {plan} subscription from monthly billing to annual invoice payment.", TicketPriority.LOW),
        ("bill_10_credit_memo", "Need a credit memo for cancelled {plan} subscription invoice {oid}.", TicketPriority.MEDIUM),
        ("bill_11_card_update", "Trying to update payment card for {plan} billing on account {aid}.", TicketPriority.MEDIUM),
        ("bill_12_po", "Our finance team pays {plan} subscription invoices via purchase order {oid}.", TicketPriority.LOW),
        ("bill_13_trial_charge", "Charged {amount} after trial ended; please refund this billing invoice {oid}.", TicketPriority.HIGH),
        ("bill_14_currency", "Can we change our billing invoice currency to EUR for {plan} subscription?", TicketPriority.LOW),
        ("bill_15_statement", "Send consolidated annual billing statement of all subscription payments for {aid}.", TicketPriority.LOW),
        ("bill_16_downgrade", "Downgraded {plan} subscription last week; next billing invoice still shows old amount.", TicketPriority.MEDIUM),
        ("bill_17_tax_exempt", "Upload tax-exempt certificate so billing invoices stop charging sales tax on {oid}.", TicketPriority.LOW),
        ("bill_18_late_fee", "Disputing {amount} late payment fee on {plan} billing invoice {oid}.", TicketPriority.MEDIUM),
        ("bill_19_dispute", "Unrecognized {amount} charge from your billing system on statement {oid}.", TicketPriority.HIGH),
        ("bill_20_auto_renew", "Turn off auto-renewal payment for {plan} subscription on account {aid}.", TicketPriority.MEDIUM),
    ],
    TicketCategory.TECHNICAL_ISSUE: [
        ("tech_01_500", "Technical error: API returns HTTP 500 server error on /v2/sync since {time_ref}.", TicketPriority.HIGH),
        ("tech_02_crash", "Application bug: desktop client crashes exporting CSV larger than {size} MB.", TicketPriority.HIGH),
        ("tech_03_timeout", "Dashboard API error: queries time out with latency spikes above {ms}ms.", TicketPriority.MEDIUM),
        ("tech_04_webhook", "Webhook delivery bug: retries fail with server error status {code}.", TicketPriority.HIGH),
        ("tech_05_sdk", "Python SDK bug after v{ver} upgrade: ImportError crash on client startup.", TicketPriority.MEDIUM),
        ("tech_06_blank", "UI rendering error: analytics tab shows blank screen in Chrome after v{ver} deploy.", TicketPriority.MEDIUM),
        ("tech_07_502", "Bad gateway HTTP 502 server error on ingest API endpoint since {time_ref}.", TicketPriority.HIGH),
        ("tech_08_memory", "Worker process memory leak crash when processing {size} MB JSON payloads.", TicketPriority.HIGH),
        ("tech_09_ws", "WebSocket connection drops every 30 seconds with transport error code {code}.", TicketPriority.MEDIUM),
        ("tech_10_csv", "Export bug: CSV download truncates at 500 rows and throws server error.", TicketPriority.MEDIUM),
        ("tech_11_deadlock", "Background job queue stuck pending with database deadlock error for {days} hours.", TicketPriority.HIGH),
        ("tech_12_cache", "Stale cache bug: deleted records still appear in API GET responses.", TicketPriority.MEDIUM),
        ("tech_13_cors", "Browser console shows CORS preflight error on /api/v2 endpoints after v{ver}.", TicketPriority.MEDIUM),
        ("tech_14_rate_limit", "Receiving spurious HTTP 429 rate-limit errors below our API quota.", TicketPriority.MEDIUM),
        ("tech_15_tls", "TLS handshake error connecting SDK v{ver} to EU endpoint since {time_ref}.", TicketPriority.HIGH),
        ("tech_16_regex", "Search filter crashes with internal server error 500 when query has parentheses.", TicketPriority.MEDIUM),
        ("tech_17_pagination", "API pagination bug: cursor returns duplicate items on page 2 of /events.", TicketPriority.LOW),
        ("tech_18_upload", "PDF upload fails with timeout error after {ms}ms for {size} MB file.", TicketPriority.MEDIUM),
        ("tech_19_outage", "Production outage: all API endpoints returning 503 service unavailable error.", TicketPriority.URGENT),
        ("tech_20_lint", "CLI tool v{ver} crashes with TypeError when config file omits optional field.", TicketPriority.MEDIUM),
    ],
    TicketCategory.ACCOUNT_ACCESS: [
        ("acc_01_2fa", "Account access locked: lost authenticator app for 2FA login on {aid}.", TicketPriority.HIGH),
        ("acc_02_sso", "SSO login error: SAML authentication fails with Invalid Assertion for {aid}.", TicketPriority.URGENT),
        ("acc_03_pw_reset", "Account password reset email never arrives when trying to sign in to {aid}.", TicketPriority.MEDIUM),
        ("acc_04_role", "User permission error: editor role gets 403 Forbidden on workspace access.", TicketPriority.MEDIUM),
        ("acc_05_invite", "Workspace invitation link expired before new user could complete login access.", TicketPriority.LOW),
        ("acc_06_lockout", "Account {aid} locked out after failed password login attempts; please unlock.", TicketPriority.HIGH),
        ("acc_07_oauth", "Google OAuth login fails with redirect_uri_mismatch on account {aid}.", TicketPriority.HIGH),
        ("acc_08_owner", "Need to transfer workspace admin access and ownership for account {aid}.", TicketPriority.MEDIUM),
        ("acc_09_mfa_reset", "Reset MFA recovery codes so teammate can regain account login access.", TicketPriority.HIGH),
        ("acc_10_scim", "SCIM user provisioning failed to grant workspace role access for {aid}.", TicketPriority.MEDIUM),
        ("acc_11_session", "Login session expires every 5 minutes forcing repeated password sign-in.", TicketPriority.MEDIUM),
        ("acc_12_email_chg", "Update primary login email address on locked account {aid}.", TicketPriority.MEDIUM),
        ("acc_13_deactivated", "Reactivate accidentally deactivated user account {aid} with viewer access.", TicketPriority.MEDIUM),
        ("acc_14_idp", "Azure AD SAML login loops back to sign-in screen without granting access.", TicketPriority.HIGH),
        ("acc_15_rbac", "Admin role cannot access billing settings tab on workspace {aid}.", TicketPriority.MEDIUM),
        ("acc_16_backup", "Need backup 2FA codes to sign in while traveling without SMS access.", TicketPriority.HIGH),
        ("acc_17_domain", "Verify domain ownership to enforce SSO login across all {aid} accounts.", TicketPriority.MEDIUM),
        ("acc_18_pat", "Personal access token shows 401 unauthorized even after password reset.", TicketPriority.MEDIUM),
        ("acc_19_guest", "Remove expired guest user access from private workspace {aid}.", TicketPriority.LOW),
        ("acc_20_ip_allow", "Locked out of account {aid} after office IP changed on SSO allowlist.", TicketPriority.HIGH),
    ],
    TicketCategory.FEATURE_REQUEST: [
        ("feat_01_dark", "Feature request: please add a native dark mode theme option across dashboards.", TicketPriority.LOW),
        ("feat_02_slack", "Feature request: add a weekly Slack digest summarizing open SLA tickets.", TicketPriority.LOW),
        ("feat_03_csv_imp", "Feature suggestion: support bulk CSV import for user provisioning.", TicketPriority.MEDIUM),
        ("feat_04_s3", "Enhancement request: scheduled S3 export of audit logs for compliance.", TicketPriority.MEDIUM),
        ("feat_05_role", "Feature request: allow custom read-only-plus-comment roles on roadmap.", TicketPriority.LOW),
        ("feat_06_filter", "API enhancement: add date-range filtering to GET /events endpoint.", TicketPriority.LOW),
        ("feat_07_shortcuts", "Feature idea: add keyboard shortcuts for faster ticket triage.", TicketPriority.LOW),
        ("feat_08_pdf_exp", "Enhancement request: export weekly KPI charts directly to PDF slides.", TicketPriority.LOW),
        ("feat_09_regex_ui", "Feature request: support regex search inside the audit log filter bar.", TicketPriority.LOW),
        ("feat_10_pin", "Feature suggestion: allow pinning favorite dashboards at top of sidebar.", TicketPriority.LOW),
        ("feat_11_webhook_rot", "Enhancement: zero-downtime webhook signing secret rotation on roadmap.", TicketPriority.MEDIUM),
        ("feat_12_scim_grp", "Feature request: support nested Azure AD group sync in SCIM.", TicketPriority.MEDIUM),
        ("feat_13_landscape", "Feature idea: support landscape chart layout on mobile viewports.", TicketPriority.LOW),
        ("feat_14_custom_fld", "Enhancement request: allow custom dropdown fields on ticket forms.", TicketPriority.MEDIUM),
        ("feat_15_graphql", "Feature request: consider adding a GraphQL query endpoint on roadmap.", TicketPriority.LOW),
        ("feat_16_retention", "Feature suggestion: configurable per-workspace log retention policies.", TicketPriority.MEDIUM),
        ("feat_17_locale", "Enhancement: add French and German UI localization options.", TicketPriority.LOW),
        ("feat_18_alert_mute", "Feature request: scheduled maintenance windows to mute alert noise.", TicketPriority.MEDIUM),
        ("feat_19_template", "Feature idea: reusable saved reply templates for support agents.", TicketPriority.LOW),
        ("feat_20_terra", "Enhancement request: official Terraform provider for workspace config.", TicketPriority.MEDIUM),
    ],
    TicketCategory.SHIPPING_DELIVERY: [
        ("ship_01_delay", "Shipping delay: order {oid} parcel stuck in transit for {days} days without tracking.", TicketPriority.MEDIUM),
        ("ship_02_wrong", "Wrong item delivered for shipment {oid}; received cables instead of sensor kit.", TicketPriority.HIGH),
        ("ship_03_damaged", "Damaged delivery: parcel {oid} arrived crushed with cracked power adapter.", TicketPriority.HIGH),
        ("ship_04_addr", "Change shipping delivery address on order {oid} before warehouse dispatch.", TicketPriority.MEDIUM),
        ("ship_05_customs", "Customs hold: carrier says shipment {oid} awaits commercial invoice for delivery.", TicketPriority.HIGH),
        ("ship_06_missing", "Missing part in delivery: package {oid} arrived without mounting bracket.", TicketPriority.MEDIUM),
        ("ship_07_lost", "Carrier marked order {oid} delivered at 2pm but parcel never arrived.", TicketPriority.HIGH),
        ("ship_08_overnight", "Upgrade shipping delivery to overnight air courier on order {oid}.", TicketPriority.MEDIUM),
        ("ship_09_wet", "Parcel {oid} arrived water-damaged during delivery; hardware PCB corroded.", TicketPriority.HIGH),
        ("ship_10_tracking", "Tracking number for shipment {oid} shows label created {days} days ago.", TicketPriority.MEDIUM),
        ("ship_11_split", "Split shipment {oid}: only one of two boxes arrived in today's delivery.", TicketPriority.MEDIUM),
        ("ship_12_return", "Need prepaid return shipping label for defective unit from order {oid}.", TicketPriority.LOW),
        ("ship_13_signature", "Require signature-on-delivery for high-value hardware shipment {oid}.", TicketPriority.LOW),
        ("ship_14_freight", "Pallet freight delivery for order {oid} needs liftgate truck scheduling.", TicketPriority.MEDIUM),
        ("ship_15_po_box", "Carrier cannot deliver parcel {oid} to PO Box; switch to street address.", TicketPriority.MEDIUM),
        ("ship_16_eta", "What is the estimated delivery date for backordered hardware in shipment {oid}?", TicketPriority.LOW),
        ("ship_17_dup_ship", "Warehouse shipped order {oid} twice; how do we return duplicate parcel?", TicketPriority.LOW),
        ("ship_18_tamper", "Security seal on shipping crate {oid} was broken upon carrier delivery.", TicketPriority.HIGH),
        ("ship_19_weight", "Courier tracking for {oid} shows wrong parcel weight; check warehouse pick.", TicketPriority.MEDIUM),
        ("ship_20_weekend", "Hold weekend delivery for shipment {oid} until Monday morning.", TicketPriority.LOW),
    ],
    TicketCategory.SECURITY_INCIDENT: [
        ("sec_01_leaked", "SECURITY INCIDENT: developer pushed leaked API token to public repo for {aid}.", TicketPriority.URGENT),
        ("sec_02_unauth", "Security alert: suspicious unauthorized login from unknown IP on {aid}.", TicketPriority.URGENT),
        ("sec_03_phish", "Security phishing incident: spoofed emails asking users for passwords.", TicketPriority.URGENT),
        ("sec_04_xss", "Security vulnerability report: stored XSS exploit found in comment preview.", TicketPriority.URGENT),
        ("sec_05_exposure", "Data breach alert: another tenant invoice appeared in portal under {oid}.", TicketPriority.URGENT),
        ("sec_06_takeover", "Suspected account takeover security breach: admin API keys rotated without auth.", TicketPriority.URGENT),
        ("sec_07_stuffing", "Active credential stuffing security attack hitting our SSO endpoint now.", TicketPriority.URGENT),
        ("sec_08_rotate", "Compromised webhook signing key on {aid}; urgent security rotation needed.", TicketPriority.URGENT),
        ("sec_09_ransom", "Ransomware security incident on integration host; need incident response.", TicketPriority.URGENT),
        ("sec_10_sqli", "Security researcher found SQL injection vulnerability in /search parameter.", TicketPriority.URGENT),
        ("sec_11_ssrf", "Security bug bounty: SSRF vulnerability allows internal metadata access.", TicketPriority.URGENT),
        ("sec_12_csrf", "Cross-site request forgery vulnerability allows unauthorized role change on {aid}.", TicketPriority.URGENT),
        ("sec_13_ssh", "Unauthorized SSH keys added to service account {aid}; suspected breach.", TicketPriority.URGENT),
        ("sec_14_exfil", "Unusual bulk data exfiltration alert triggered in security audit log for {aid}.", TicketPriority.URGENT),
        ("sec_15_idor", "IDOR security vulnerability: changing doc ID exposes other orgs on {oid}.", TicketPriority.URGENT),
        ("sec_16_malware", "Malicious payload detected in uploaded attachment on workspace {aid}.", TicketPriority.URGENT),
        ("sec_17_jwt", "Security finding: JWT signature validation accepts alg=none tokens.", TicketPriority.URGENT),
        ("sec_18_bucket", "Public S3 bucket exposure found containing backup snapshots for {aid}.", TicketPriority.URGENT),
        ("sec_19_impersonate", "Security incident: attacker impersonating support staff to steal MFA codes.", TicketPriority.URGENT),
        ("sec_20_cve", "Critical zero-day CVE vulnerability reported in PDF parser dependency.", TicketPriority.URGENT),
    ],
    TicketCategory.GENERAL_INQUIRY: [
        ("gen_01_pricing", "General inquiry: compare features in Pro versus Enterprise annual plans.", TicketPriority.LOW),
        ("gen_02_soc2", "General question: where can procurement download your SOC 2 Type II report?", TicketPriority.LOW),
        ("gen_03_hours", "General inquiry: what are your standard support hours and SLA response times?", TicketPriority.LOW),
        ("gen_04_edu", "General question: do you offer academic or non-profit pricing discounts?", TicketPriority.LOW),
        ("gen_05_region", "General inquiry: which cloud data residency regions are available in EU?", TicketPriority.MEDIUM),
        ("gen_06_demo", "General question: can we schedule an onboarding product demo for 10 users?", TicketPriority.LOW),
        ("gen_07_iso", "Procurement inquiry: share your ISO 27001 certificate and DPA document.", TicketPriority.LOW),
        ("gen_08_sandbox", "General inquiry: is a free sandbox environment available for evaluation?", TicketPriority.LOW),
        ("gen_09_status", "General question: where are uptime history and SLA terms published?", TicketPriority.LOW),
        ("gen_10_migrate", "General inquiry: do you have documentation for migrating from v1 to v2?", TicketPriority.LOW),
        ("gen_11_partner", "General question: who do we contact about your technology partner program?", TicketPriority.LOW),
        ("gen_12_hipaa", "Compliance inquiry: do Enterprise plans include a signed HIPAA BAA?", TicketPriority.MEDIUM),
        ("gen_13_limits", "General question: what are the API rate limits on the Team tier?", TicketPriority.LOW),
        ("gen_14_gdpr", "General inquiry: how do we submit a GDPR data deletion request?", TicketPriority.MEDIUM),
        ("gen_15_training", "General question: do you offer live administrator certification training?", TicketPriority.LOW),
        ("gen_16_browsers", "General inquiry: which browser versions are officially supported?", TicketPriority.LOW),
        ("gen_17_uptime", "General question: what was your historical API availability last quarter?", TicketPriority.LOW),
        ("gen_18_reseller", "General inquiry: can we purchase licenses through an authorized reseller?", TicketPriority.LOW),
        ("gen_19_glossary", "General question: where can I find definitions of dashboard KPI metrics?", TicketPriority.LOW),
        ("gen_20_contact", "General inquiry: what is the mailing address for legal notices?", TicketPriority.LOW),
    ],
}

_AMBIGUOUS_TAILS = [
    " Also, we had a billing question on the side.",
    " Please check if this is related to our recent account login issue.",
    " Let us know if this affects our upcoming shipment or API setup.",
    " Not sure if this is a bug or a feature request.",
]

_PLANS = ["Pro", "Enterprise", "Team", "Growth"]
_MONTHS = ["January", "February", "March", "April", "May", "June"]
_CODES = ["402", "429", "502", "503", "E_TIMEOUT"]
_TIMES = ["yesterday", "this morning", "Monday", "the last deploy"]


def _apply_typo(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    candidates = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    if not candidates:
        return text
    idx = rng.choice(candidates)
    w = words[idx]
    pos = rng.randint(1, len(w) - 2)
    words[idx] = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
    return " ".join(words)


def generate_synthetic_dataset(
    seed: int = 42,
    tickets_per_template: int = 6,
    ambiguous_rate: float = 0.10,
    label_noise_rate: float = 0.04,
) -> tuple[list[SyntheticTicket], DatasetMetadata]:
    """Generate a deterministic synthetic support-ticket dataset."""
    rng = random.Random(seed)
    all_categories = list(TicketCategory)
    tickets: list[SyntheticTicket] = []
    idx_counter = 0

    for category, templates in _CATEGORY_TEMPLATES.items():
        for template_id, raw_template, base_priority in templates:
            for _ in range(tickets_per_template):
                idx_counter += 1
                oid = f"ORD-{rng.randint(100000, 999999)}"
                aid = f"ACCT-{rng.randint(10000, 99999)}"
                body = raw_template.format(
                    oid=oid,
                    aid=aid,
                    plan=rng.choice(_PLANS),
                    amount=f"${rng.choice([29, 49, 99, 199])}",
                    month=rng.choice(_MONTHS),
                    code=rng.choice(_CODES),
                    days=rng.randint(2, 14),
                    time_ref=rng.choice(_TIMES),
                    size=rng.choice([50, 100, 250]),
                    ms=rng.randint(1200, 9500),
                    ver=f"2.{rng.randint(0, 9)}.{rng.randint(0, 5)}",
                )

                is_ambiguous = rng.random() < ambiguous_rate
                if is_ambiguous:
                    body += rng.choice(_AMBIGUOUS_TAILS)

                if rng.random() < 0.25:
                    body = _apply_typo(body, rng)

                case_roll = rng.random()
                if case_roll < 0.12:
                    body = body.lower()
                elif case_roll < 0.18:
                    body = body.upper()

                if rng.random() < 0.45:
                    sig_user = f"user{rng.randint(10, 999)}@example.com"
                    sig_phone = f"555-01{rng.randint(10, 99)}"
                    body += f"\n--\nThanks,\nAlex ({sig_user}, {sig_phone})"

                assigned_cat = category
                is_noisy = False
                if rng.random() < label_noise_rate:
                    other_cats = [c for c in all_categories if c != category]
                    assigned_cat = rng.choice(other_cats)
                    is_noisy = True

                tickets.append(
                    SyntheticTicket(
                        ticket_id=f"SYN-{idx_counter:05d}",
                        template_id=template_id,
                        group_id=template_id,
                        text=body,
                        category=assigned_cat,
                        priority=base_priority,
                        target_team=CATEGORY_TO_TEAM[assigned_cat],
                        is_ambiguous=is_ambiguous,
                        is_noisy_label=is_noisy,
                        synthetic=True,
                    )
                )

    rng.shuffle(tickets)
    cat_counts = dict(sorted(Counter(t.category.value for t in tickets).items()))
    pri_counts = dict(sorted(Counter(t.priority.value for t in tickets).items()))
    metadata = DatasetMetadata(
        seed=seed,
        total_tickets=len(tickets),
        num_groups=len({t.group_id for t in tickets}),
        category_counts=cat_counts,
        priority_counts=pri_counts,
        ambiguous_count=sum(1 for t in tickets if t.is_ambiguous),
        noisy_label_count=sum(1 for t in tickets if t.is_noisy_label),
    )
    return tickets, metadata
