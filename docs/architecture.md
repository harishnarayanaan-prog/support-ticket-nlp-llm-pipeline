# Architecture

```mermaid
flowchart LR
    T["Raw Ticket Text (Untrusted)"] --> R["PII Redaction (redaction.py)"]
    R --> F["Word + Char TF-IDF + Classifiers (pipeline.py)"]
    F --> D{"Routing Rules (router.py)"}
    D -->|"security_incident or sec keywords"| S["URGENT -> security"]
    D -->|"confidence >= validation_threshold"| Q["Target Team Queue"]
    D -->|"confidence < validation_threshold"| L["LLMProvider Tiebreaker (mock, no LLM / env-gated)"]
    L -->|"valid enum"| H["human_review (with rationale)"]
    L -->|"invalid / out-of-enum"| H
```
