# ML Methodology & Pre-Registered Protocol (`ticketrouter`)

> **Synthetic Data Notice:** All datasets (`generator.py`, `data/hard_set_dev.jsonl`, `data/hard_set_final.jsonl`) are 100% synthetic. Results reflect synthetic evaluation only and must not be presented as real-world customer-support accuracy.

## 1. Pre-Registered Evaluation Protocol (Frozen Before Final Run)

1. **PII Redaction First:** `redact_pii` runs on every ticket before feature extraction, training, evaluation, logging, or API responses.
2. **Generator v2:** 7 categories × 20 template groups per category = **140 template groups** (`tickets_per_template=6`, 840 tickets total). Each template combines category-level core domain vocabulary with template-specific phrasing, plus ~10% ambiguous multi-intent tails and 4% label noise.
3. **Group-Disjoint Stratified Splits:**
   - Every category's 20 groups are partitioned strictly by `group_id`: **12 train groups, 4 validation groups, 4 test groups** per category (`84` train, `28` val, `28` test groups; zero group overlap; every class guaranteed `>= 3` groups in every split).
4. **Model Selection Grid (Repeated GroupKFold on `train + val` only):**
   - Feature extractors: `word(1,2)`, `char_wb(2,5)`, or `both`.
   - `LogisticRegression`: `C` in `{0.3, 1.0, 3.0, 10.0}` × `class_weight` in `{None, "balanced"}`.
   - `LinearSVC` (wrapped in group-disjoint `CalibratedClassifierCV`): `C` in `{0.1, 0.3, 1.0}`.
   - Selected by mean repeated `GroupKFold` (`n_splits=4`, `n_repeats=2`) macro-F1 on `train + val` only.
5. **Calibration & Validation Threshold:**
   - Probability calibration uses group-disjoint `GroupKFold` inside `CalibratedClassifierCV`; ECE is reported before and after calibration.
   - Confidence threshold is selected on `val` only as the highest threshold in `[0.35..0.80]` achieving `>= 0.90` accepted accuracy with `>= 0.50` coverage (fallback `0.50`).
6. **Frozen Keyword Baseline:** `_KEYWORD_RULES` are derived from category definitions before evaluating held-out or `hard_set_final`.
7. **Locked Final Evaluation:**
   - Held-out template groups (`n=168`, 28 groups) with **95% bootstrap CIs** (1,000 resamples by `group_id`).
   - `data/hard_set_final.jsonl` (`n=84`, 12 per class, `"author-written synthetic; not independent real-world data"`) with **95% bootstrap CIs** (1,000 resamples by ticket). `data/hard_set_dev.jsonl` (`n=84`) is reserved for development error analysis only.
8. **Ablations:** Word-only vs char-only vs both (`word+char`), and unredacted vs redacted text.

## 2. Final Observed Results (Frozen Seed 42, `mock, no LLM`)

- **Selected Primary Model (via repeated `GroupKFold` on `train+val`):** `tfidf_calibrated_svc` (`validation_threshold = 0.40`).

### Held-Out Synthetic Templates (`n=168`, 28 groups, 95% bootstrap CI by group)

| Model | Macro-F1 (95% CI) | Top-2 Acc | ECE (After Cal.) | ECE (Before Cal.) |
|---|---|---:|---:|---:|
| `dummy_majority` | `0.0344` `[0.0083, 0.0614]` | `0.2798` | `0.8631` | — |
| `keyword_rules` (frozen) | `0.8583` `[0.6865, 0.9342]` | `0.9821` | `0.1548` | — |
| `tfidf_logreg` | `0.9455` `[0.7922, 0.9870]` | `0.9762` | `0.0710` | `0.5078` |
| `tfidf_calibrated_svc` (selected) | `0.9455` `[0.7922, 0.9870]` | `0.9762` | `0.0913` | — |

### Locked Hard Set (`data/hard_set_final.jsonl`, `n=84`, 95% bootstrap CI by ticket)
*Label: `"author-written synthetic; not independent real-world data"`*

| Model | Macro-F1 (95% CI) | Top-2 Acc | ECE (After Cal.) | ECE (Before Cal.) |
|---|---|---:|---:|---:|
| `dummy_majority` | `0.0357` `[0.0190, 0.0527]` | `0.2857` | `0.8571` | — |
| `keyword_rules` (frozen) | `0.2098` `[0.1192, 0.2849]` | `0.3929` | `0.1047` | — |
| `tfidf_logreg` | `0.5718` `[0.4447, 0.6733]` | `0.8214` | `0.1308` | `0.3368` |
| `tfidf_calibrated_svc` (selected) | `0.5907` `[0.4649, 0.6903]` | `0.8095` | `0.1159` | — |

### Ablation Results (Held-Out Synthetic Templates, Seed 42)
- `word(1,2)`: `0.9455` | `char_wb(2,5)`: `0.9763` | `both`: `0.9455`
- `unredacted`: `0.9455` vs `redacted`: `0.9455` (PII redaction preserves full synthetic accuracy).
