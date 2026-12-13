"""Tests for generator determinism, zero group leakage, and verified model persistence."""

import json
from pathlib import Path

import pytest

from ticketrouter.evaluate import evaluate_model_on_tickets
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
    t1, m1 = generate_synthetic_dataset(seed=77, tickets_per_template=4)
    t2, m2 = generate_synthetic_dataset(seed=77, tickets_per_template=4)
    assert m1 == m2
    assert [t.model_dump() for t in t1] == [t.model_dump() for t in t2]

    s1 = split_by_group(t1, seed=77)
    s2 = split_by_group(t2, seed=77)
    b1 = train_models(s1, seed=77, feature_mode="word")
    b2 = train_models(s2, seed=77, feature_mode="word")
    r1 = evaluate_model_on_tickets(b1["models"]["tfidf_logreg"], "tfidf_logreg", s1.test, "test")
    r2 = evaluate_model_on_tickets(b2["models"]["tfidf_logreg"], "tfidf_logreg", s2.test, "test")
    assert r1.macro_f1 == r2.macro_f1
    assert r1.ece == r2.ece


@pytest.mark.parametrize("split_name", ["train", "val", "test"])
def test_every_class_has_at_least_three_groups_per_split(split_name: str) -> None:
    tickets, meta = generate_synthetic_dataset(seed=42)
    assert meta.num_groups == 140
    split = split_by_group(tickets, seed=42)
    items = getattr(split, split_name)
    for cat in TicketCategory:
        groups = {t.group_id for t in items if t.category == cat}
        assert len(groups) >= 3


def test_group_split_zero_overlap_and_train_only_vocabulary() -> None:
    tickets, _ = generate_synthetic_dataset(seed=42, tickets_per_template=4)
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
    sel_name = bundle["selected_model_name"]
    word_vec = bundle["models"][sel_name].named_steps["features"].transformer_list[0][1]
    assert canary not in word_vec.vocabulary_

    sel_metrics = evaluate_model_on_tickets(
        bundle["models"][sel_name], sel_name, split.test, "test", bootstrap_by_group=True
    )
    dummy_metrics = evaluate_model_on_tickets(
        bundle["models"]["dummy_majority"], "dummy_majority", split.test, "test"
    )
    assert 0.0 <= sel_metrics.macro_f1 <= 1.0
    assert sel_metrics.macro_f1_ci95 is not None
    assert sel_metrics.macro_f1 > dummy_metrics.macro_f1 + 0.15
    assert 0.0 <= sel_metrics.top2_accuracy <= 1.0
    assert 0.0 <= sel_metrics.ece <= 1.0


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
