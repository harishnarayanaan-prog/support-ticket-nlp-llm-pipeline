# Model Card — `ticketrouter`

## Intended Use
- Educational/portfolio demonstration of an offline-first support-ticket NLP classification, PII-redaction, and rule-guarded routing pipeline.
- **Not for real tickets:** Trained and evaluated exclusively on synthetic data (`"synthetic": true`).

## Training & Evaluation Data
- **Synthetic Generator (`generator.py`)**: 7 categories (`billing`, `technical_issue`, `account_access`, `feature_request`, `shipping_delivery`, `security_incident`, `general_inquiry`), 42 template groups (`6` per category), seeded typos, casing noise, fake `example.com`/`555-01xx` signatures, 12% ambiguous tails, and 4% label noise.
- **Hard Set (`data/hard_set.jsonl`)**: 63 author-written paraphrased tickets (`9` per category), labelled `"author-written synthetic; not independent real-world data"`.

## Observed Metrics (Seed 42, `mock, no LLM`)

| Model | Held-Out Templates Macro-F1 (n=168) | Held-Out Top-2 Acc | Hard Set Macro-F1 (n=63) | Hard Set Top-2 Acc |
|---|---:|---:|---:|---:|
| `dummy_majority` | `0.0357` | `0.2798` | `0.0357` | `0.2857` |
| `keyword_rules` | `0.8390` | `0.9524` | `0.3092` | `0.5238` |
| `tfidf_logreg` (selected) | `0.1634` | `0.4702` | `0.5645` | `0.6667` |
| `tfidf_calibrated_svc` | `0.1612` | `0.4821` | `0.3953` | `0.6984` |

## Known Limitations
- With only 6 distinct templates per category, holding out 2 template groups per category leaves unseen domain vocabulary in `split.test`, explaining `tfidf_logreg` macro-F1 `0.1634` on held-out templates vs `0.5645` on the paraphrased `hard_set.jsonl`.
- No real customer tickets or live LLM endpoints were evaluated.
