# Model Card — `ticketrouter`

## Intended Use
- Educational/portfolio demonstration of an offline-first support-ticket NLP classification, PII-redaction, and rule-guarded routing pipeline.
- **Not for real tickets:** Trained and evaluated exclusively on synthetic data (`"synthetic": true`).

## What the Models Can and Cannot Do
- **Can do:** Redact PII (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, Luhn-valid `[REDACTED_CARD]`, `[REDACTED_ID]`), classify synthetic support tickets across 7 categories with calibrated probabilities, escalate `security_incident` tickets to `urgent` + `security`, and route low-confidence tickets to `human_review` (optionally consulting a schema-validated `LLMProvider`).
- **Cannot do:** Generalize reliably to real-world customer prose without domain retraining; handle arbitrary multi-turn conversations; or replace human security triage.

## Training & Evaluation Data
- **Generator v2 (`generator.py`)**: 7 categories × 20 template groups = **140 template groups** (`840` tickets at `tickets_per_template=6`), combining shared category-level core vocabulary with varied phrasing, ~10% ambiguous multi-intent tails, and 4% label noise.
- **Hard Set v2**: `data/hard_set_dev.jsonl` (`84` tickets, error analysis only) and `data/hard_set_final.jsonl` (`84` tickets, locked, `"author-written synthetic; not independent real-world data"`).

## Observed Metrics (Seed 42, `mock, no LLM`)

| Model | Held-Out Macro-F1 (95% CI, n=168) | Hard Set Final Macro-F1 (95% CI, n=84) | Hard Set Top-2 |
|---|---:|---:|---:|
| `dummy_majority` | `0.0344` `[0.0083, 0.0614]` | `0.0357` `[0.0190, 0.0527]` | `0.2857` |
| `keyword_rules` (frozen) | `0.8583` `[0.6865, 0.9342]` | `0.2098` `[0.1192, 0.2849]` | `0.3929` |
| `tfidf_logreg` | `0.9455` `[0.7922, 0.9870]` | `0.5718` `[0.4447, 0.6733]` | `0.8214` |
| `tfidf_calibrated_svc` (selected) | `0.9455` `[0.7922, 0.9870]` | `0.5907` `[0.4649, 0.6903]` | `0.8095` |

- **Calibration (`tfidf_logreg`):** ECE improved from `0.5078` (uncalibrated) to `0.0710` (group-disjoint sigmoid calibration) on held-out, and `0.3368` -> `0.1308` on `hard_set_final`. Selected `tfidf_calibrated_svc` achieved ECE `0.0913` (held-out) and `0.1159` (`hard_set_final`).
- **Coverage vs Accuracy (`tfidf_calibrated_svc` on `hard_set_final`):** `thr=0.4`: coverage `0.8333` / acc `0.6429`; `thr=0.6`: coverage `0.4762` / acc `0.8250`; `thr=0.7`: coverage `0.2738` / acc `0.9130`.
