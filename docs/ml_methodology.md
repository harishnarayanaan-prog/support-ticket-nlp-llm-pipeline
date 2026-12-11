# ML Methodology & Ablation

## Leakage Prevention
1. **PII Redaction First**: `redact_pii` runs before vectorization, logging, or API responses.
2. **Group-Stratified Split (`split_by_group`)**: Tickets are grouped by `group_id` and assigned to `train`, `val`, or `test` with **zero `group_id` overlap**.
3. **Train-Only Fitting**: `TfidfVectorizer` (word 1–2 grams + char_wb 3–5 grams) and `GroupKFold` (`C` selection) fit strictly on `train`.
4. **Validation-Only Thresholding**: `validation_threshold = 0.50` is selected on `val` only; `test` is evaluated once.

## Ablation Results (Held-Out Synthetic Templates, Seed 42)
- **Word-only TF-IDF (`tfidf_logreg`)**: Macro-F1 = `0.1924`
- **Char-only TF-IDF (`tfidf_logreg`)**: Macro-F1 = `0.1980`
- **Word + Char TF-IDF (`tfidf_logreg`)**: Macro-F1 = `0.1634`
- **Unredacted vs Redacted (`tfidf_logreg`)**: Unredacted Macro-F1 = `0.1847` vs Redacted Macro-F1 = `0.1634` (redacting `ORD-*`/`ACCT-*` removes synthetic ID tokens while preserving privacy).
