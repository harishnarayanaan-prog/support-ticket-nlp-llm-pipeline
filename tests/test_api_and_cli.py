"""Tests for FastAPI endpoints, CORS, size limits, PII-safe logs, and Typer CLI."""

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ticketrouter.api import create_app
from ticketrouter.cli import app as cli_app
from ticketrouter.generator import generate_synthetic_dataset
from ticketrouter.pipeline import save_model_bundle, split_by_group, train_models

runner = CliRunner()


@pytest.fixture(scope="module")
def saved_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    m_dir = tmp_path_factory.mktemp("models")
    tickets, _ = generate_synthetic_dataset(seed=42, tickets_per_template=6)
    split = split_by_group(tickets, seed=42)
    bundle = train_models(split, seed=42, feature_mode="word")
    save_model_bundle(bundle, m_dir)
    return m_dir


def test_api_endpoints_cors_and_pii_safe_logs(
    saved_model_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    app = create_app(model_dir=saved_model_dir)
    with TestClient(app) as client:
        h = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert h.status_code == 200
        assert h.json()["synthetic"] is True
        assert h.headers.get("access-control-allow-origin") == "http://localhost:5173"

        bad_cors = client.get("/api/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in bad_cors.headers

        info = client.get("/api/model/info")
        assert info.status_code == 200
        assert info.json()["synthetic"] is True
        assert info.json()["provider_label"] == "mock, no LLM"

        raw_email = "private.person@example.com"
        r_cls = client.post(
            "/api/tickets/classify",
            json={"text": f"Charged twice on ORD-123456. Contact {raw_email} 🚀"},
        )
        assert r_cls.status_code == 200
        assert raw_email not in r_cls.text
        assert raw_email not in caplog.text

        r_route = client.post("/api/tickets/route", json={"text": "HTTP 500 error on /v2/sync"})
        assert r_route.status_code == 200
        assert r_route.json()["synthetic"] is True

        r_batch = client.post(
            "/api/tickets/batch",
            json={"tickets": [{"text": "Need VAT receipt"}, {"text": "App crashes on export"}]},
        )
        assert r_batch.status_code == 200
        assert len(r_batch.json()) == 2


@pytest.mark.parametrize(
    ("endpoint", "payload", "expected_status"),
    [
        pytest.param("/api/tickets/classify", {"text": ""}, 422, id="empty_text_422"),
        pytest.param("/api/tickets/classify", {"text": "   \n\t  "}, 422, id="whitespace_422"),
        pytest.param("/api/tickets/route", {"text": "x" * 10050}, 413, id="oversized_text_413"),
        pytest.param(
            "/api/tickets/batch",
            {"tickets": [{"text": "hello"} for _ in range(55)]},
            413,
            id="oversized_batch_413",
        ),
    ],
)
def test_api_validation_and_size_limits(
    saved_model_dir: Path, endpoint: str, payload: dict, expected_status: int
) -> None:
    app = create_app(model_dir=saved_model_dir)
    with TestClient(app) as client:
        resp = client.post(endpoint, json=payload)
        assert resp.status_code == expected_status


def test_cli_commands_and_error_exits(tmp_path: Path) -> None:
    gen_file = tmp_path / "tickets.jsonl"
    m_dir = tmp_path / "models"

    r_gen = runner.invoke(cli_app, ["generate", "--seed", "42", "--out", str(gen_file)])
    assert r_gen.exit_code == 0
    assert gen_file.exists()

    r_train = runner.invoke(cli_app, ["train", "--seed", "42", "--model-dir", str(m_dir)])
    assert r_train.exit_code == 0

    r_eval = runner.invoke(
        cli_app,
        [
            "evaluate",
            "--seed",
            "42",
            "--model-dir",
            str(m_dir),
            "--hard-set",
            "data/hard_set_final.jsonl",
            "--no-ablation",
        ],
    )
    assert r_eval.exit_code == 0
    assert (m_dir / "evaluation_report.json").exists()

    r_cls = runner.invoke(cli_app, ["classify", "Charged twice", "--model-dir", str(m_dir)])
    assert r_cls.exit_code == 0

    batch_in = tmp_path / "batch.txt"
    batch_in.write_text("App crashes on CSV export\n", encoding="utf-8")
    r_route = runner.invoke(cli_app, ["route", str(batch_in), "--model-dir", str(m_dir)])
    assert r_route.exit_code == 0

    # Bad inputs -> non-zero exit codes
    assert runner.invoke(cli_app, ["classify", "   ", "--model-dir", str(m_dir)]).exit_code != 0
    assert runner.invoke(cli_app, ["route", str(tmp_path / "missing.txt")]).exit_code != 0
