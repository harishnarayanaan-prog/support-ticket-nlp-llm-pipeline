"""Tests for generator determinism, zero group leakage, and verified model persistence."""

import json
from pathlib import Path

import pytest

from ticketrouter.evaluate import evaluate_model_on_tickets, run_full_evaluation
from ticketrouter.generator import generate_synthetic_dataset
from ticketrouter.models import SyntheticTicket, TargetTeam, TicketCategory, TicketPriority
from ticketrouter.pipeline import (
    classify_text,
    load_model_bundle,
    save_model_bundle,
    split_by_group,
    train_models,
)


def test_generator_and_training_determinism() -> None:
    t1, m1 = generate_synthetic_dataset(seed=77, tickets_per_template=6)
    t2, m2 = generate_synthetic_dataset(seed=77, tickets_per_template=6)
    assert m1 == m2
    assert [t.model_dump() for t in t1] == [t.model_dump() for t in t2]

    _, r1 = run_full_evaluation(seed=77)
    _, r2 = run_full_evaluation(seed=77)
    assert r1.held_out_results[2].macro_f1 == r2.held_out_results[2].macro_f1


def test_group_split_zero_overlap_and_train_only_vocabulary() -> None:
    tickets, _ = generate_synthetic_dataset(seed=42, tickets_per_template=8)
    split = split_by_group(tickets, seed=42)

    train_groups = {t.group_id for t in split.train}
    val_groups = {t.group_id for t in split.val}
    test_groups = {t.group_id for t in split.test}
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    assert train_groups.isdisjoint(val_groups)

    # Inject a canary token only in test split; train vectorizer must never include it
    canary = "zxqcanarytoken991"
    split.test[0] = SyntheticTicket(
        ticket_id="CANARY-1",
        template_id="canary_tpl",
        group_id="canary_grp",
        text=f"Billing question with {canary}",
        category=TicketCategory.BILLING,
        priority=TicketPriority.LOW,
        target_team=TargetTeam.BILLING_OPS,
    )
    bundle = train_models(split, seed=42)
    word_vec = bundle["models"]["tfidf_logreg"].named_steps["features"].transformer_list[0][1]
    assert canary not in word_vec.vocabulary_

    metrics = evaluate_model_on_tickets(
        bundle["models"]["tfidf_logreg"], "tfidf_logreg", split.test, "test"
    )
    assert 0.0 <= metrics.macro_f1 <= 1.0
    assert 0.0 <= metrics.top2_accuracy <= 1.0
    assert 0.0 <= metrics.ece <= 1.0


def test_save_load_roundtrip_and_hash_mismatch_refused(tmp_path: Path) -> None:
    tickets, _ = generate_synthetic_dataset(seed=42, tickets_per_template=6)
    split = split_by_group(tickets, seed=42)
    bundle = train_models(split, seed=42)

    save_model_bundle(bundle, tmp_path)
    reloaded = load_model_bundle(tmp_path)

    sample = "HTTP 500 error on /v2/sync"
    r1 = classify_text(sample, bundle)
    r2 = classify_text(sample, reloaded)
    assert r1.predicted_category == r2.predicted_category
    assert r1.confidence == r2.confidence

    # Tamper metadata sha256 -> must refuse to unpickle
    meta_path = tmp_path / "ticket_bundle.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        load_model_bundle(tmp_path)
