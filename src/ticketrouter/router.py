"""Routing engine combining ML classification, business rules, and LLM tiebreaker."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import ValidationError

from ticketrouter.llm_provider import LLMProvider, get_llm_provider
from ticketrouter.models import (
    CATEGORY_TO_TEAM,
    RoutingDecision,
    TargetTeam,
    TicketCategory,
    TicketPriority,
)
from ticketrouter.pipeline import classify_text

logger = logging.getLogger("ticketrouter.router")

_URGENT_KEYWORDS = ("outage", "production down", "data breach", "ransomware", "p0")
_SECURITY_KEYWORDS = (
    "data breach",
    "ransomware",
    "phishing",
    "stored xss",
    "reflected xss",
    "account takeover",
    "leaked",
    "api token",
    "compromised",
)


def route_ticket(
    text: str,
    bundle: dict[str, Any],
    llm_provider: LLMProvider | None = None,
    use_llm_tiebreaker: bool = True,
) -> RoutingDecision:
    """Classify and route a ticket with security escalation and human_review fallback.

    Rules:
    1. PII is redacted before classification or logging.
    2. security_incident always escalates to URGENT priority and SECURITY team.
    3. Confidence below validation_threshold routes to human_review (invoking optional
       LLM tiebreaker first; any invalid/out-of-enum LLM output falls back to human_review).
    """
    clf_res = classify_text(text, bundle)
    provider = llm_provider or get_llm_provider()
    threshold = float(bundle.get("validation_threshold", 0.50))

    category = clf_res.predicted_category
    priority = clf_res.predicted_priority
    team = CATEGORY_TO_TEAM[category]

    # Keyword SLA boost for production-down technical incidents
    low = clf_res.redacted_text.lower()
    if category == TicketCategory.TECHNICAL_ISSUE and any(kw in low for kw in _URGENT_KEYWORDS):
        priority = TicketPriority.URGENT

    # Rule: security_incident (or explicit security-incident keywords) always escalates
    if category == TicketCategory.SECURITY_INCIDENT or any(kw in low for kw in _SECURITY_KEYWORDS):
        decision = RoutingDecision(
            redacted_text=clf_res.redacted_text,
            category=TicketCategory.SECURITY_INCIDENT,
            priority=TicketPriority.URGENT,
            target_team=TargetTeam.SECURITY,
            confidence=clf_res.confidence,
            needs_human_review=False,
            escalated_security=True,
            used_llm_tiebreaker=False,
            provider_label=provider.provider_label,
            reason="Security incident escalated to urgent priority for security team.",
        )
        logger.info("routed category=%s team=%s conf=%.3f", decision.category.value, decision.target_team.value, decision.confidence)
        return decision

    # Low-confidence handling
    if clf_res.confidence < threshold:
        llm_fallback = False
        used_llm = False
        reason = f"Confidence {clf_res.confidence:.2f} below threshold {threshold:.2f}; routed to human_review."
        if use_llm_tiebreaker:
            used_llm = True
            try:
                judgment = provider.resolve(clf_res.redacted_text, clf_res)
                # Guard: security_incident from LLM also escalates
                if judgment.category == TicketCategory.SECURITY_INCIDENT:
                    return RoutingDecision(
                        redacted_text=clf_res.redacted_text,
                        category=TicketCategory.SECURITY_INCIDENT,
                        priority=TicketPriority.URGENT,
                        target_team=TargetTeam.SECURITY,
                        confidence=clf_res.confidence,
                        needs_human_review=False,
                        escalated_security=True,
                        used_llm_tiebreaker=True,
                        provider_label=provider.provider_label,
                        reason=f"Tiebreaker ({provider.provider_label}) escalated security_incident.",
                    )
                # Low-confidence tickets remain flagged for human_review when threshold not met
                reason = (
                    f"Low confidence ({clf_res.confidence:.2f} < {threshold:.2f}); "
                    f"tiebreaker ({provider.provider_label}) suggested {judgment.team.value}; "
                    "queued for human_review."
                )
            except (ValidationError, ValueError, KeyError, Exception):
                llm_fallback = True
                reason = "Invalid/failed LLM tiebreaker output; fell back safely to human_review."

        decision = RoutingDecision(
            redacted_text=clf_res.redacted_text,
            category=category,
            priority=priority,
            target_team=TargetTeam.HUMAN_REVIEW,
            confidence=clf_res.confidence,
            needs_human_review=True,
            escalated_security=False,
            used_llm_tiebreaker=used_llm,
            llm_fallback_triggered=llm_fallback,
            provider_label=provider.provider_label,
            reason=reason,
        )
        logger.info("routed category=%s team=%s conf=%.3f", decision.category.value, decision.target_team.value, decision.confidence)
        return decision

    decision = RoutingDecision(
        redacted_text=clf_res.redacted_text,
        category=category,
        priority=priority,
        target_team=team,
        confidence=clf_res.confidence,
        needs_human_review=False,
        escalated_security=False,
        used_llm_tiebreaker=False,
        provider_label=provider.provider_label,
        reason=f"Routed to {team.value} above confidence threshold {threshold:.2f}.",
    )
    logger.info("routed category=%s team=%s conf=%.3f", decision.category.value, decision.target_team.value, decision.confidence)
    return decision
