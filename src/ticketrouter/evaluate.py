"""Evaluation metrics, calibration (ECE), threshold curves, hard-set loading, and ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from ticketrouter.generator import generate_synthetic_dataset
from ticketrouter.models import (
    EvaluationMetrics,
    EvaluationReport,
    SyntheticTicket,
    TicketCategory,
)
from ticketrouter.pipeline import GroupSplitData, split_by_group, train_models
from ticketrouter.redaction import redact_pii


def compute_ece(probs: np.ndarray, y_true_idx: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over predicted confidences."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true_idx).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi if i == n_bins - 1 else confidences < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return round(float(ece), 4)


def evaluate_model_on_tickets(
    model: Any,
    model_name: str,
    tickets: list[SyntheticTicket],
    dataset_label: str,
) -> EvaluationMetrics:
    """Evaluate a classifier on a list of tickets (redacting PII first)."""
    texts = [redact_pii(t.text).redacted_text for t in tickets]
    y_true = [t.category.value for t in tickets]
    labels = [c.value for c in TicketCategory]

    probs = model.predict_proba(texts)
    model_classes = list(model.classes_)
    # Align probability columns to canonical TicketCategory order
    aligned_probs = np.zeros((len(texts), len(labels)), dtype=np.float64)
    for col_idx, lbl in enumerate(labels):
        if lbl in model_classes:
            aligned_probs[:, col_idx] = probs[:, model_classes.index(lbl)]

    y_pred_idx = np.argmax(aligned_probs, axis=1)
    y_pred = [labels[i] for i in y_pred_idx]
    y_true_idx = np.array([labels.index(y) for y in y_true])

    macro_f1 = round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4)

    # Top-2 accuracy
    top2_indices = np.argsort(aligned_probs, axis=1)[:, -2:]
    top2_acc = round(
        float(np.mean([y_true_idx[i] in top2_indices[i] for i in range(len(tickets))])),
        4,
    )

    ece = compute_ece(aligned_probs, y_true_idx)

    prec, rec, f1_arr, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_arr[i]), 4),
        }
        for i, lbl in enumerate(labels)
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    confidences = np.max(aligned_probs, axis=1)
    correct = (y_pred_idx == y_true_idx).astype(float)
    threshold_analysis = []
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        mask = confidences >= thr
        cov = round(float(np.mean(mask)), 4)
        acc = round(float(np.mean(correct[mask])), 4) if np.any(mask) else 0.0
        threshold_analysis.append({"threshold": thr, "coverage": cov, "accuracy": acc})

    return EvaluationMetrics(
        model_name=model_name,
        dataset_label=dataset_label,
        num_samples=len(tickets),
        macro_f1=macro_f1,
        top2_accuracy=top2_acc,
        ece=ece,
        per_class=per_class,
        confusion_matrix=cm,
        labels=labels,
        threshold_analysis=threshold_analysis,
    )


def load_hard_set(path: Path) -> list[SyntheticTicket]:
    """Load author-written synthetic hard_set.jsonl tickets."""
    tickets: list[SyntheticTicket] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tickets.append(SyntheticTicket.model_validate_json(line))
    return tickets


def run_ablation(split: GroupSplitData, seed: int = 42) -> dict[str, Any]:
    """Run word-only vs char-only vs word+char and unredacted vs redacted ablations."""
    results: dict[str, Any] = {}
    for mode in ("word", "char", "word_char"):
        bundle = train_models(split, seed=seed, feature_mode=mode)
        sel = bundle["selected_model_name"]
        metrics = evaluate_model_on_tickets(
            bundle["models"][sel], sel, split.test, f"ablation_{mode}"
        )
        results[f"features_{mode}_macro_f1"] = metrics.macro_f1

    # Redaction effect check (unredacted train/test vs redacted train/test)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from ticketrouter.pipeline import build_tfidf_union

    raw_pipe = Pipeline(
        [
            ("features", build_tfidf_union("word_char")),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
        ]
    )
    raw_pipe.fit([t.text for t in split.train], [t.category.value for t in split.train])
    raw_preds = raw_pipe.predict([t.text for t in split.test])
    labels = [c.value for c in TicketCategory]
    raw_f1 = round(
        float(
            f1_score(
                [t.category.value for t in split.test],
                raw_preds,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        4,
    )
    results["unredacted_logreg_macro_f1"] = raw_f1
    results["redacted_logreg_macro_f1"] = results["features_word_char_macro_f1"]
    return results


def run_full_evaluation(
    seed: int = 42,
    hard_set_path: Path | None = None,
) -> tuple[dict[str, Any], EvaluationReport]:
    """Generate synthetic dataset, train models, evaluate held-out & hard set."""
    tickets, _ = generate_synthetic_dataset(seed=seed)
    split = split_by_group(tickets, seed=seed)
    bundle = train_models(split, seed=seed)

    held_out_results = [
        evaluate_model_on_tickets(mdl, name, split.test, "held_out_synthetic_templates")
        for name, mdl in bundle["models"].items()
    ]

    hard_results: list[EvaluationMetrics] = []
    if hard_set_path is not None and hard_set_path.exists():
        hard_tickets = load_hard_set(hard_set_path)
        for name, mdl in bundle["models"].items():
            hard_results.append(
                evaluate_model_on_tickets(
                    mdl,
                    name,
                    hard_tickets,
                    "author-written synthetic; not independent real-world data",
                )
            )

    ablation = run_ablation(split, seed=seed)
    report = EvaluationReport(
        seed=seed,
        selected_model=bundle["selected_model_name"],
        validation_threshold=bundle["validation_threshold"],
        held_out_results=held_out_results,
        hard_set_results=hard_results,
        ablation=ablation,
        synthetic=True,
    )
    return bundle, report
