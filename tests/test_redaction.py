"""Parametrized tests for PII redaction before feature extraction or logging."""

import pytest

from ticketrouter.redaction import is_luhn_valid, redact_pii


@pytest.mark.parametrize(
    ("raw_text", "expected_substr", "forbidden_substr"),
    [
        pytest.param(
            "Contact me at alice.dev@example.com for details.",
            "[REDACTED_EMAIL]",
            "alice.dev@example.com",
            id="redact_email",
        ),
        pytest.param(
            "Call +1-555-010-9988 or (555) 012-3456 or 555-0142.",
            "[REDACTED_PHONE]",
            "555-0142",
            id="redact_phone_formats",
        ),
        pytest.param(
            "Card ending failed: " + "4111" + "1111" + "1111" + "1111",
            "[REDACTED_CARD]",
            "4111111111111111",
            id="redact_luhn_valid_card",
        ),
        pytest.param(
            "Order ORD-441122 on account ACCT-99881 failed.",
            "[REDACTED_ID]",
            "ORD-441122",
            id="redact_order_and_account_ids",
        ),
    ],
)
def test_redact_pii_masks_sensitive_tokens(
    raw_text: str, expected_substr: str, forbidden_substr: str
) -> None:
    res = redact_pii(raw_text)
    assert expected_substr in res.redacted_text
    assert forbidden_substr not in res.redacted_text


@pytest.mark.parametrize(
    "raw_text",
    [
        pytest.param("HTTP 500 and 404 errors on v2.1.0 in 2026", id="preserve_status_and_versions"),
        pytest.param("Latency spiked to 3500ms after 10000 rows", id="preserve_metrics_and_counts"),
        pytest.param(
            "Non-Luhn number 4111111111111112 should remain",
            id="preserve_non_luhn_digits",
        ),
    ],
)
def test_redact_pii_preserves_non_pii_numbers(raw_text: str) -> None:
    res = redact_pii(raw_text)
    assert res.redacted_text == raw_text
    assert is_luhn_valid("4111111111111112") is False
