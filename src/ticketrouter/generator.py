"""Seeded synthetic customer-support ticket generator (all data synthetic)."""

import random
from collections import Counter

from ticketrouter.models import (
    CATEGORY_TO_TEAM,
    DatasetMetadata,
    SyntheticTicket,
    TicketCategory,
    TicketPriority,
)

# Each category has distinct template groups so GroupShuffleSplit can isolate templates.
_CATEGORY_TEMPLATES: dict[TicketCategory, list[tuple[str, str, TicketPriority]]] = {
    TicketCategory.BILLING: [
        ("bill_dup_charge", "I was charged twice on invoice {oid} for {plan}. Please refund the duplicate {amount} charge.", TicketPriority.HIGH),
        ("bill_cancel_sub", "How do I cancel my {plan} subscription before the next billing cycle on {month}?", TicketPriority.MEDIUM),
        ("bill_vat_receipt", "Can you send an updated PDF receipt with tax ID for order {oid}?", TicketPriority.LOW),
        ("bill_failed_card", "My payment method failed with error {code} when renewing {plan}. Account {aid}.", TicketPriority.HIGH),
        ("bill_prorate", "We upgraded from Starter to {plan} mid-month; why does the invoice show full price?", TicketPriority.MEDIUM),
        ("bill_refund_status", "I requested a refund {days} days ago for {oid} and haven't received it yet.", TicketPriority.MEDIUM),
    ],
    TicketCategory.TECHNICAL_ISSUE: [
        ("tech_500_api", "Our integration keeps getting HTTP 500 Internal Server Error on /v2/sync since {time_ref}.", TicketPriority.HIGH),
        ("tech_crash_export", "The desktop app crashes whenever I export a CSV larger than {size} MB on Windows.", TicketPriority.HIGH),
        ("tech_slow_query", "Dashboard queries are timing out after 30s with latency spikes above {ms}ms.", TicketPriority.MEDIUM),
        ("tech_webhook_retry", "Webhooks are not firing for completed jobs; retry queue shows status {code}.", TicketPriority.HIGH),
        ("tech_sdk_import", "After upgrading to v{ver}, Python SDK raises ImportError on client initialization.", TicketPriority.MEDIUM),
        ("tech_ui_blank", "The analytics tab renders a blank white screen in Chrome after the latest release.", TicketPriority.MEDIUM),
    ],
    TicketCategory.ACCOUNT_ACCESS: [
        ("acc_2fa_lockout", "I lost my authenticator device and cannot pass 2FA to sign into {aid}.", TicketPriority.HIGH),
        ("acc_sso_saml", "Our SAML SSO login fails with 'Invalid Assertion' for users in the engineering group.", TicketPriority.URGENT),
        ("acc_pw_reset", "Password reset emails are not arriving at my inbox for account {aid}.", TicketPriority.MEDIUM),
        ("acc_role_perm", "A teammate has editor role but still gets 403 Forbidden when opening workspace settings.", TicketPriority.MEDIUM),
        ("acc_invite_expired", "The workspace invitation link expired before our new hire could accept it.", TicketPriority.LOW),
        ("acc_locked_attempts", "My account was locked after too many failed sign-in attempts; please unlock {aid}.", TicketPriority.HIGH),
    ],
    TicketCategory.FEATURE_REQUEST: [
        ("feat_dark_mode", "Would love a native dark theme option across the reporting pages.", TicketPriority.LOW),
        ("feat_slack_digest", "Could you add a weekly Slack digest summarizing open SLA breaches?", TicketPriority.LOW),
        ("feat_bulk_csv", "Please support bulk CSV import for user provisioning instead of one-by-one.", TicketPriority.MEDIUM),
        ("feat_audit_export", "We need scheduled S3 export of audit logs for compliance archival.", TicketPriority.MEDIUM),
        ("feat_custom_role", "Is it on the roadmap to allow custom read-only-plus-comment roles?", TicketPriority.LOW),
        ("feat_api_filter", "Adding date-range filtering to GET /events would save us significant bandwidth.", TicketPriority.LOW),
    ],
    TicketCategory.SHIPPING_DELIVERY: [
        ("ship_delayed_pkg", "Order {oid} has been stuck in transit for {days} days with no tracking update.", TicketPriority.MEDIUM),
        ("ship_wrong_item", "We received the wrong hardware kit for order {oid}; we ordered the sensor bundle.", TicketPriority.HIGH),
        ("ship_damaged_box", "The parcel for {oid} arrived crushed and one power adapter is cracked.", TicketPriority.HIGH),
        ("ship_addr_change", "Can I update the delivery address on order {oid} before it leaves the warehouse?", TicketPriority.MEDIUM),
        ("ship_customs_hold", "Carrier says shipment {oid} is held at customs awaiting commercial invoice.", TicketPriority.HIGH),
        ("ship_missing_part", "Package {oid} arrived today but the mounting bracket is missing from the box.", TicketPriority.MEDIUM),
    ],
    TicketCategory.SECURITY_INCIDENT: [
        ("sec_leaked_token", "URGENT: A developer accidentally pushed an API token to a public repo for {aid}.", TicketPriority.URGENT),
        ("sec_unauth_login", "We see suspicious logins from an unknown IP in our audit log on account {aid}.", TicketPriority.URGENT),
        ("sec_phishing", "Users received a phishing email impersonating your support domain asking for passwords.", TicketPriority.URGENT),
        ("sec_xss_report", "Security researcher report: stored XSS possible in ticket comment preview field.", TicketPriority.URGENT),
        ("sec_data_exposure", "Another tenant's invoice PDF briefly appeared in our portal under {oid}.", TicketPriority.URGENT),
        ("sec_ransom_alert", "Possible account takeover: all admin API keys were rotated without our authorization.", TicketPriority.URGENT),
    ],
    TicketCategory.GENERAL_INQUIRY: [
        ("gen_pricing_tier", "What is the difference between the Pro and Enterprise annual plans?", TicketPriority.LOW),
        ("gen_soc2_doc", "Where can our procurement team download your latest SOC 2 Type II summary?", TicketPriority.LOW),
        ("gen_support_hours", "What are your standard support hours and SLA response times for EMEA?", TicketPriority.LOW),
        ("gen_edu_discount", "Do you offer academic or non-profit pricing for university labs?", TicketPriority.LOW),
        ("gen_data_region", "Which cloud regions are available for EU data residency?", TicketPriority.MEDIUM),
        ("gen_onboarding", "Can we schedule a 30-minute onboarding walkthrough for our 10-person team?", TicketPriority.LOW),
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
    tickets_per_template: int = 12,
    ambiguous_rate: float = 0.12,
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
