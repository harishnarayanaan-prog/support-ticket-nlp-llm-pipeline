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

> **Dataset Notice:** `synthetic; author-written; not real-world accuracy`. Lead with `hard_set_final`; the held-out template score (`n=168`) is a sanity check on easy synthetic data.

| Model | Hard Set Final Macro-F1 (95% CI, n=84) | Hard Set Top-2 | Held-Out Template Sanity Check (95% CI, n=168) |
|---|---:|---:|---:|
| `tfidf_calibrated_svc` (selected) | `0.5907` `[0.4649, 0.6903]` | `0.8095` | `0.9455` `[0.7922, 0.9870]` |
| `tfidf_logreg` | `0.5718` `[0.4447, 0.6733]` | `0.8214` | `0.9455` `[0.7922, 0.9870]` |
| `keyword_rules` (frozen) | `0.2098` `[0.1192, 0.2849]` | `0.3929` | `0.8583` `[0.6865, 0.9342]` |
| `dummy_majority` | `0.0357` `[0.0190, 0.0527]` | `0.2857` | `0.0344` `[0.0083, 0.0614]` |

- **Model Distinctness Verification:** `tfidf_logreg` (`LogisticRegression(C=0.3, class_weight='balanced')`) and `tfidf_calibrated_svc` (`CalibratedClassifierCV(LinearSVC(C=0.1))`) are distinct fitted models (`lr is not svc`). They agree on `168/168` easy held-out template tickets (`0` prediction differences, hence identical `0.9455` sanity-check F1) and differ on `12/84` tickets in `hard_set_final`.
- **Calibration (`tfidf_logreg`):** ECE improved from `0.5078` (uncalibrated) to `0.0710` (group-disjoint sigmoid calibration) on held-out, and `0.3368` -> `0.1308` on `hard_set_final`. Selected `tfidf_calibrated_svc` achieved ECE `0.0913` (held-out) and `0.1159` (`hard_set_final`).

### Error Analysis on `hard_set_dev` (`n=84`, Report-Only)

- **Top confusions (`tfidf_calibrated_svc`):** `feature_request -> technical_issue` (`4`), `billing -> general_inquiry` (`2`), `account_access -> security_incident` (`2`), `billing -> security_incident` (`1`), `billing -> shipping_delivery` (`1`), `technical_issue -> security_incident` (`1`).
- **Per-class F1 (`hard_set_dev`):** `billing: 0.8000`, `technical_issue: 0.7333`, `account_access: 0.7368`, `feature_request: 0.7619`, `shipping_delivery: 0.9167`, `security_incident: 0.7857`, `general_inquiry: 0.8462`.

### Per-Class Results on `hard_set_final` (`n=84`, 95% Bootstrap CI, seed=42)

> **Statistical Caveat:** Per-class results on `hard_set_final` are **too noisy to rank classes** (only ~12 tickets per class, resulting in wide overlapping 95% CIs such as `[0.2000, 0.7500]`).

| Category | F1 | 95% Bootstrap CI |
|---|---:|---|
| `billing` | `0.5556` | `[0.2000, 0.8000]` |
| `technical_issue` | `0.5455` | `[0.3125, 0.7368]` |
| `account_access` | `0.5455` | `[0.2500, 0.7692]` |
| `feature_request` | `0.5000` | `[0.2000, 0.7500]` |
| `shipping_delivery` | `0.6429` | `[0.4000, 0.8235]` |
| `security_incident` | `0.6316` | `[0.2857, 0.8571]` |
| `general_inquiry` | `0.7143` | `[0.4706, 0.8800]` |

### Coverage vs Accuracy (`human_review` Threshold on `hard_set_final`, `n=84`)

| Confidence Threshold | Auto-Routed (`n`) | Coverage | Auto-Routed Accuracy |
|---:|---:|---:|---:|
| `0.30` | `80` | `0.9524` | `0.6000` |
| `0.40` | `70` | `0.8333` | `0.6429` |
| `0.50` | `51` | `0.6071` | `0.7255` |
| `0.60` | `40` | `0.4762` | `0.8250` |
| `0.70` | `23` | `0.2738` | `0.9130` |
| `0.80` | `9` | `0.1071` | `0.8889` |
