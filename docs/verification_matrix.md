# Verification Matrix

Allowed labels: `Implemented` | `Unit-test verified` | `Integration-test verified` | `Mock-verified` | `Lint verified` | `Build verified` | `Simulation verified` | `Hardware verified` | `Not verified`.

| Feature | Verification Target | Status Label |
|---|---|---|
| PII redaction (emails, phones, Luhn cards, order/account IDs, non-PII preserved) | `tests/test_redaction.py` (7 parametrized cases) | Unit-test verified |
| Seeded synthetic generator & determinism | `tests/test_generator_and_pipeline.py::test_generator_and_training_determinism` | Simulation verified |
| Group-disjoint split & train-only vocabulary | `tests/test_generator_and_pipeline.py::test_group_split_zero_overlap_and_train_only_vocabulary` | Unit-test verified |
| `joblib` persistence & SHA-256 tamper refusal | `tests/test_generator_and_pipeline.py::test_save_load_roundtrip_and_hash_mismatch_refused` | Unit-test verified |
| Routing rules, security escalation, prompt-injection safety | `tests/test_router_and_llm.py` | Unit-test verified |
| `OpenAICompatibleLLMProvider` & invalid-enum fallback (`httpx.MockTransport`) | `tests/test_router_and_llm.py::test_low_confidence_routes_to_human_review_and_invalid_llm_falls_back` | Mock-verified |
| FastAPI endpoints, CORS, `422`/`413`, PII-safe logs & Typer CLI | `tests/test_api_and_cli.py` | Integration-test verified |
| Static lint (`ruff`) | `ruff check src tests` | Lint verified |
| Live real-LLM run, React dashboard, drift monitor, Docker | Pending (COULD tier) | Not verified |
