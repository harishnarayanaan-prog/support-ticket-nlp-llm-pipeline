"""Evaluation metrics, bootstrap 95% CIs, ECE before/after calibration, and ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from ticketrouter.generator import generate_synthetic_dataset
from ticketrouter.models import (
    EvaluationMetrics,
    EvaluationReport,
    SyntheticTicket,
    TicketCategory,
)
from ticketrouter.pipeline import GroupSplitData, build_tfidf_union, split_by_group, train_models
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
            ece += (np.sum(mask) / n) * abs(
                float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask]))
            )
    return round(float(ece), 4)


def _fast_macro_f1_idx(yt_idx: np.ndarray, yp_idx: np.ndarray, n_classes: int) -> float:
    """Fast exact macro-F1 over integer class indices [0..n_classes-1]."""
    f1_sum = 0.0
    for c in range(n_classes):
        tp = int(np.sum((yt_idx == c) & (yp_idx == c)))
        fp = int(np.sum((yt_idx != c) & (yp_idx == c)))
        fn = int(np.sum((yt_idx == c) & (yp_idx != c)))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1_sum += (2.0 * tp) / denom
    return f1_sum / n_classes


def _bootstrap_macro_f1_ci(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    groups: list[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% bootstrap CI for macro-F1 (by group if provided, else by ticket)."""
    rng = np.random.default_rng(seed)
    lbl_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    yt = np.array([lbl_to_idx[y] for y in y_true], dtype=np.int64)
    yp = np.array([lbl_to_idx[y] for y in y_pred], dtype=np.int64)
    n_classes = len(labels)
    boot_scores: list[float] = []

    if groups is not None and len(set(groups)) > 1:
        grp_arr = np.array(groups)
        uniq = np.unique(grp_arr)
        grp_indices = [np.where(grp_arr == g)[0] for g in uniq]
        for _ in range(n_boot):
            chosen = rng.integers(0, len(grp_indices), size=len(grp_indices))
            idx = np.concatenate([grp_indices[c] for c in chosen])
            boot_scores.append(_fast_macro_f1_idx(yt[idx], yp[idx], n_classes))
    else:
        n = len(yt)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot_scores.append(_fast_macro_f1_idx(yt[idx], yp[idx], n_classes))

    lo, hi = np.percentile(boot_scores, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def evaluate_model_on_tickets(
    model: Any,
    model_name: str,
    tickets: list[SyntheticTicket],
    dataset_label: str,
    bootstrap_by_group: bool = False,
    uncalibrated_model: Any | None = None,
) -> EvaluationMetrics:
    """Evaluate a classifier on a list of tickets (redacting PII first)."""
    texts = [redact_pii(t.text).redacted_text for t in tickets]
    y_true = [t.category.value for t in tickets]
    labels = [c.value for c in TicketCategory]

    probs = model.predict_proba(texts)
    model_classes = list(model.classes_)
    aligned_probs = np.zeros((len(texts), len(labels)), dtype=np.float64)
    for col_idx, lbl in enumerate(labels):
        if lbl in model_classes:
            aligned_probs[:, col_idx] = probs[:, model_classes.index(lbl)]

    y_pred_idx = np.argmax(aligned_probs, axis=1)
    y_pred = [labels[i] for i in y_pred_idx]
    y_true_idx = np.array([labels.index(y) for y in y_true])

    macro_f1 = round(
        float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4
    )
    ci95 = _bootstrap_macro_f1_ci(
        y_true,
        y_pred,
        labels,
        groups=[t.group_id for t in tickets] if bootstrap_by_group else None,
    )

    top2_indices = np.argsort(aligned_probs, axis=1)[:, -2:]
    top2_acc = round(
        float(np.mean([y_true_idx[i] in top2_indices[i] for i in range(len(tickets))])),
        4,
    )

    ece = compute_ece(aligned_probs, y_true_idx)
    ece_before: float | None = None
    if uncalibrated_model is not None:
        raw_probs = uncalibrated_model.predict_proba(texts)
        raw_classes = list(uncalibrated_model.classes_)
        aligned_raw = np.zeros((len(texts), len(labels)), dtype=np.float64)
        for col_idx, lbl in enumerate(labels):
            if lbl in raw_classes:
                aligned_raw[:, col_idx] = raw_probs[:, raw_classes.index(lbl)]
        ece_before = compute_ece(aligned_raw, y_true_idx)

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
        macro_f1_ci95=ci95,
        top2_accuracy=top2_acc,
        ece=ece,
        ece_before_calibration=ece_before,
        per_class=per_class,
        confusion_matrix=cm,
        labels=labels,
        threshold_analysis=threshold_analysis,
    )


def load_hard_set(path: Path) -> list[SyntheticTicket]:
    """Load author-written synthetic hard_set JSONL tickets."""
    tickets: list[SyntheticTicket] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tickets.append(SyntheticTicket.model_validate_json(line))
    return tickets


def run_ablation(split: GroupSplitData, seed: int = 42) -> dict[str, Any]:
    """Run word-only vs char-only vs both and unredacted vs redacted ablations."""
    results: dict[str, Any] = {}
    for mode in ("word", "char", "both"):
        bundle = train_models(split, seed=seed, feature_mode=mode)
        sel = bundle["selected_model_name"]
        metrics = evaluate_model_on_tickets(
            bundle["models"][sel], sel, split.test, f"ablation_{mode}", bootstrap_by_group=True
        )
        results[f"features_{mode}_macro_f1"] = metrics.macro_f1

    raw_pipe = Pipeline(
        [
            ("features", build_tfidf_union("both")),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ]
    )
    tv_items = split.train + split.val
    raw_pipe.fit([t.text for t in tv_items], [t.category.value for t in tv_items])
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
    results["redacted_selected_macro_f1"] = results["features_both_macro_f1"]
    return results


def run_full_evaluation(
    seed: int = 42,
    hard_set_path: Path | None = None,
    include_ablation: bool = True,
) -> tuple[dict[str, Any], EvaluationReport]:
    """Generate synthetic dataset, train models, evaluate held-out & hard set."""
    tickets, _ = generate_synthetic_dataset(seed=seed)
    split = split_by_group(tickets, seed=seed)
    bundle = train_models(split, seed=seed)

    held_out_results = [
        evaluate_model_on_tickets(
            mdl,
            name,
            split.test,
            "held_out_synthetic_templates",
            bootstrap_by_group=True,
            uncalibrated_model=bundle["uncalibrated_logreg"] if name == "tfidf_logreg" else None,
        )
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
                    bootstrap_by_group=False,
                    uncalibrated_model=(
                        bundle["uncalibrated_logreg"] if name == "tfidf_logreg" else None
                    ),
                )
            )

    ablation = run_ablation(split, seed=seed) if include_ablation else {}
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
