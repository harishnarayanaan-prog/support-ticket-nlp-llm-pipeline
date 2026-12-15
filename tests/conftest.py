"""Session-scoped fixtures for fast, deterministic unit and integration tests."""

from pathlib import Path
from typing import Any

import pytest

from ticketrouter.generator import generate_synthetic_dataset
from ticketrouter.pipeline import save_model_bundle, split_by_group, train_models


@pytest.fixture(scope="session")
def session_split_small() -> Any:
    tickets, _ = generate_synthetic_dataset(seed=42, tickets_per_template=4)
    return split_by_group(tickets, seed=42)


@pytest.fixture(scope="session")
def session_bundle_small(session_split_small: Any) -> dict:
    return train_models(session_split_small, seed=42, feature_mode="word")


@pytest.fixture(scope="session")
def session_saved_model_dir(
    tmp_path_factory: pytest.TempPathFactory,
    session_bundle_small: dict,
) -> Path:
    m_dir = tmp_path_factory.mktemp("session_models")
    save_model_bundle(session_bundle_small, m_dir)
    return m_dir
