"""Group-aware splitting, feature pipeline, model selection, and verified persistence."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ticketrouter.models import (
    ClassificationResult,
    SyntheticTicket,
    TicketCategory,
    TicketPriority,
)
from ticketrouter.redaction import redact_pii

MODEL_FORMAT_VERSION = "2.0.0"

# Frozen category-definition keyword baseline (derived from domain definitions, not test errors)
_KEYWORD_RULES: dict[str, tuple[str, ...]] = {
    TicketCategory.SECURITY_INCIDENT.value: (
        "security", "breach", "phishing", "xss", "vulnerability", "unauthorized", "ransomware", "compromised",
    ),
    TicketCategory.BILLING.value: (
        "billing", "invoice", "payment", "refund", "subscription", "charge", "charged", "tax",
    ),
    TicketCategory.TECHNICAL_ISSUE.value: (
        "error", "bug", "crash", "crashes", "timeout", "latency", "outage", "api",
    ),
    TicketCategory.ACCOUNT_ACCESS.value: (
        "account", "access", "login", "password", "sso", "2fa", "mfa", "locked",
    ),
    TicketCategory.SHIPPING_DELIVERY.value: (
        "shipping", "delivery", "shipment", "parcel", "carrier", "tracking", "warehouse", "customs",
    ),
    TicketCategory.FEATURE_REQUEST.value: (
        "feature", "enhancement", "roadmap", "suggestion", "support", "add", "allow",
    ),
    TicketCategory.GENERAL_INQUIRY.value: (
        "inquiry", "question", "pricing", "compliance", "documentation", "hours", "residency",
    ),
}


class KeywordRuleClassifier(BaseEstimator, ClassifierMixin):
    """Deterministic keyword-rule baseline classifier with normalized scores."""

    def fit(self, X: list[str], y: list[str]) -> KeywordRuleClassifier:
        self.classes_ = np.array(sorted(set(y)))
        return self

    def predict_proba(self, X: list[str]) -> np.ndarray:
        probs = np.zeros((len(X), len(self.classes_)), dtype=np.float64)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        for row_idx, text in enumerate(X):
            low = text.lower()
            scores = np.full(len(self.classes_), 0.05, dtype=np.float64)
            for cat, kws in _KEYWORD_RULES.items():
                if cat in class_to_idx:
                    hits = sum(1 for kw in kws if kw in low)
                    scores[class_to_idx[cat]] += float(hits)
            probs[row_idx] = scores / np.sum(scores)
        return probs

    def predict(self, X: list[str]) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


@dataclass(frozen=True)
class GroupSplitData:
    """Strictly group-disjoint train, validation, and test splits."""

    train: list[SyntheticTicket]
    val: list[SyntheticTicket]
    test: list[SyntheticTicket]


def split_by_group(
    tickets: list[SyntheticTicket],
    seed: int = 42,
    test_size: float = 0.20,
    val_size: float = 0.25,
    min_groups_per_class: int = 3,
) -> GroupSplitData:
    """Split tickets strictly by group_id, guaranteeing >= min_groups_per_class in every split."""
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[SyntheticTicket]] = {}
    for t in tickets:
        by_group.setdefault(t.group_id, []).append(t)

    by_cat_group: dict[str, list[str]] = {}
    for gid, grp_tickets in sorted(by_group.items()):
        primary_cat = Counter(t.category.value for t in grp_tickets).most_common(1)[0][0]
        by_cat_group.setdefault(primary_cat, []).append(gid)

    train: list[SyntheticTicket] = []
    val: list[SyntheticTicket] = []
    test: list[SyntheticTicket] = []

    for _cat, grp_ids in sorted(by_cat_group.items()):
        rng.shuffle(grp_ids)
        n = len(grp_ids)
        n_test = max(min_groups_per_class, int(round(n * test_size)))
        n_val = max(min_groups_per_class, int(round((n - n_test) * val_size)))
        if n - n_test - n_val < min_groups_per_class:
            raise ValueError(
                f"Category {_cat} has only {n} groups; cannot allocate >= {min_groups_per_class} per split"
            )
        for g in grp_ids[:n_test]:
            test.extend(by_group[g])
        for g in grp_ids[n_test : n_test + n_val]:
            val.extend(by_group[g])
        for g in grp_ids[n_test + n_val :]:
            train.extend(by_group[g])

    tr_g = {t.group_id for t in train}
    va_g = {t.group_id for t in val}
    te_g = {t.group_id for t in test}
    assert tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g) and tr_g.isdisjoint(va_g)

    for split_name, split_items in (("train", train), ("val", val), ("test", test)):
        for cat in TicketCategory:
            cat_groups = {t.group_id for t in split_items if t.category == cat}
            assert len(cat_groups) >= min_groups_per_class, (
                f"{split_name} has only {len(cat_groups)} groups for {cat.value}"
            )

    return GroupSplitData(train=train, val=val, test=test)


def build_tfidf_union(mode: str = "both") -> FeatureUnion:
    """Create TF-IDF feature extractor: word(1,2), char_wb(2,5), or both."""
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        max_features=10000,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        sublinear_tf=True,
        min_df=2,
        max_features=15000,
    )
    if mode == "word":
        return FeatureUnion([("word", word_vec)])
    if mode == "char":
        return FeatureUnion([("char", char_vec)])
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def _redact_texts(tickets: list[SyntheticTicket]) -> list[str]:
    return [redact_pii(t.text).redacted_text for t in tickets]


def _build_cv_fold_matrices(
    fmode: str,
    x_items: list[str],
    y_items: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 4,
    n_repeats: int = 2,
    seed: int = 42,
) -> list[tuple[Any, np.ndarray, Any, np.ndarray]]:
    """Fit TF-IDF on train fold only for each repeated GroupKFold split."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    folds: list[tuple[Any, np.ndarray, Any, np.ndarray]] = []

    for _ in range(n_repeats):
        shuffled_groups = unique_groups.copy()
        rng.shuffle(shuffled_groups)
        group_remap = {g: idx for idx, g in enumerate(shuffled_groups)}
        remapped = np.array([group_remap[g] for g in groups])
        gkf = GroupKFold(n_splits=min(n_splits, len(unique_groups)))
        for tr_idx, va_idx in gkf.split(x_items, y_items, groups=remapped):
            vec = build_tfidf_union(fmode)
            x_tr_mat = vec.fit_transform([x_items[i] for i in tr_idx])
            x_va_mat = vec.transform([x_items[i] for i in va_idx])
            folds.append((x_tr_mat, y_items[tr_idx], x_va_mat, y_items[va_idx]))
    return folds


def _eval_cached_folds_f1(
    make_clf: Any,
    folds: list[tuple[Any, np.ndarray, Any, np.ndarray]],
    labels: list[str],
) -> float:
    scores: list[float] = []
    for x_tr_mat, y_tr, x_va_mat, y_va in folds:
        clf = make_clf()
        clf.fit(x_tr_mat, y_tr)
        preds = clf.predict(x_va_mat)
        scores.append(float(f1_score(y_va, preds, labels=labels, average="macro", zero_division=0)))
    return float(np.mean(scores))


def train_models(
    split: GroupSplitData,
    seed: int = 42,
    feature_mode: str | None = None,
) -> dict[str, Any]:
    """Select & fit models via repeated GroupKFold on train+val; threshold on val only."""
    x_train = _redact_texts(split.train)
    y_train = np.array([t.category.value for t in split.train])
    g_train = np.array([t.group_id for t in split.train])
    y_train_pri = [t.priority.value for t in split.train]

    x_val = _redact_texts(split.val)
    y_val = np.array([t.category.value for t in split.val])

    x_tv = x_train + x_val
    y_tv = np.concatenate([y_train, y_val])
    g_tv = np.array([t.group_id for t in split.train] + [t.group_id for t in split.val])
    labels = [c.value for c in TicketCategory]

    # 1. Majority baseline (fit on train+val)
    dummy_model = DummyClassifier(strategy="most_frequent")
    dummy_model.fit(x_tv, y_tv)

    # 2. Frozen keyword-rule baseline
    keyword_model = KeywordRuleClassifier()
    keyword_model.fit(x_tv, list(y_tv))

    # 3. Fixed pre-registered grid search via repeated GroupKFold on train+val only
    feat_modes = (feature_mode,) if feature_mode is not None else ("word", "char", "both")
    best_logreg_cfg: dict[str, Any] = {"feat": "both", "c": 1.0, "cw": None, "cv_f1": -1.0}
    best_svc_cfg: dict[str, Any] = {"feat": "both", "c": 0.3, "cv_f1": -1.0}

    for fmode in feat_modes:
        folds = _build_cv_fold_matrices(fmode, x_tv, y_tv, g_tv, seed=seed)
        for cand_c in (0.3, 1.0, 3.0, 10.0):
            for cw in (None, "balanced"):
                cv_score = _eval_cached_folds_f1(
                    lambda c=cand_c, w=cw: LogisticRegression(
                        C=c, class_weight=w, max_iter=1000, random_state=seed
                    ),
                    folds,
                    labels,
                )
                if cv_score > best_logreg_cfg["cv_f1"]:
                    best_logreg_cfg = {"feat": fmode, "c": cand_c, "cw": cw, "cv_f1": cv_score}

        for cand_c in (0.1, 0.3, 1.0):
            cv_score = _eval_cached_folds_f1(
                lambda c=cand_c: LinearSVC(C=c, random_state=seed),
                folds,
                labels,
            )
            if cv_score > best_svc_cfg["cv_f1"]:
                best_svc_cfg = {"feat": fmode, "c": cand_c, "cv_f1": cv_score}

    # Uncalibrated LogReg & Calibrated LogReg (group-disjoint calibration)
    uncalibrated_logreg = Pipeline(
        [
            ("features", build_tfidf_union(best_logreg_cfg["feat"])),
            (
                "clf",
                LogisticRegression(
                    C=best_logreg_cfg["c"],
                    class_weight=best_logreg_cfg["cw"],
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )
    uncalibrated_logreg.fit(x_tv, y_tv)

    # Group-disjoint calibration on train+val
    gkf_cal = list(GroupKFold(n_splits=3).split(x_tv, y_tv, groups=g_tv))
    calibrated_logreg = Pipeline(
        [
            ("features", build_tfidf_union(best_logreg_cfg["feat"])),
            (
                "clf",
                CalibratedClassifierCV(
                    LogisticRegression(
                        C=best_logreg_cfg["c"],
                        class_weight=best_logreg_cfg["cw"],
                        max_iter=1000,
                        random_state=seed,
                    ),
                    cv=gkf_cal,
                    method="sigmoid",
                ),
            ),
        ]
    )
    calibrated_logreg.fit(x_tv, y_tv)

    # Group-disjoint Calibrated LinearSVC
    calibrated_svc = Pipeline(
        [
            ("features", build_tfidf_union(best_svc_cfg["feat"])),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(C=best_svc_cfg["c"], random_state=seed),
                    cv=gkf_cal,
                    method="sigmoid",
                ),
            ),
        ]
    )
    calibrated_svc.fit(x_tv, y_tv)

    selected_name = (
        "tfidf_logreg"
        if best_logreg_cfg["cv_f1"] >= best_svc_cfg["cv_f1"]
        else "tfidf_calibrated_svc"
    )

    # Priority model (fit on train+val)
    priority_pipe = Pipeline(
        [
            ("features", build_tfidf_union("both")),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ]
    )
    priority_pipe.fit(x_train + x_val, y_train_pri + [t.priority.value for t in split.val])

    # Validation-only threshold selection (fit a temp model on TRAIN only to avoid val leakage)
    val_selector_pipe = Pipeline(
        [
            ("features", build_tfidf_union(best_logreg_cfg["feat"])),
            (
                "clf",
                LogisticRegression(
                    C=best_logreg_cfg["c"],
                    class_weight=best_logreg_cfg["cw"],
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )
    val_selector_pipe.fit(x_train, y_train)
    val_probs = np.max(val_selector_pipe.predict_proba(x_val), axis=1)
    val_correct = (val_selector_pipe.predict(x_val) == y_val).astype(float)

    selected_threshold = 0.50
    for thr in np.linspace(0.80, 0.35, num=10):
        mask = val_probs >= thr
        if float(np.mean(mask)) >= 0.50 and float(np.mean(val_correct[mask])) >= 0.90:
            selected_threshold = round(float(thr), 2)
            break

    return {
        "models": {
            "dummy_majority": dummy_model,
            "keyword_rules": keyword_model,
            "tfidf_logreg": calibrated_logreg,
            "tfidf_calibrated_svc": calibrated_svc,
        },
        "uncalibrated_logreg": uncalibrated_logreg,
        "selected_model_name": selected_name,
        "priority_model": priority_pipe,
        "validation_threshold": selected_threshold,
        "best_logreg_cfg": best_logreg_cfg,
        "best_svc_cfg": best_svc_cfg,
        "seed": seed,
        "model_version": MODEL_FORMAT_VERSION,
        "g_train_count": len(set(g_train)),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model_bundle(bundle: dict[str, Any], model_dir: Path) -> tuple[Path, Path]:
    """Persist trained bundle to local model_dir with SHA-256 metadata verification."""
    model_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = model_dir / "ticket_bundle.joblib"
    meta_path = model_dir / "ticket_bundle.meta.json"

    joblib.dump(bundle, bundle_path)
    digest = _sha256_file(bundle_path)
    meta = {
        "model_version": bundle["model_version"],
        "selected_model_name": bundle["selected_model_name"],
        "validation_threshold": bundle["validation_threshold"],
        "best_logreg_cfg": bundle["best_logreg_cfg"],
        "best_svc_cfg": bundle["best_svc_cfg"],
        "seed": bundle["seed"],
        "sha256": digest,
        "synthetic": True,
        "warning": "Only load joblib artifacts generated locally; never unpickle untrusted files.",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bundle_path, meta_path


def load_model_bundle(model_dir: Path) -> dict[str, Any]:
    """Load bundle from local model_dir after verifying directory boundary & SHA-256."""
    resolved_dir = model_dir.resolve()
    bundle_path = (resolved_dir / "ticket_bundle.joblib").resolve()
    meta_path = (resolved_dir / "ticket_bundle.meta.json").resolve()

    if bundle_path.parent != resolved_dir or meta_path.parent != resolved_dir:
        raise ValueError("Model artifact path escaped local models directory")
    if not bundle_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Trained model bundle or metadata not found")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_hash = meta.get("sha256", "")
    actual_hash = _sha256_file(bundle_path)
    if not expected_hash or actual_hash != expected_hash:
        raise ValueError("Model bundle SHA-256 metadata mismatch; refusing to unpickle")

    return joblib.load(bundle_path)


def classify_text(text: str, bundle: dict[str, Any]) -> ClassificationResult:
    """Redact PII and classify a single ticket string using the primary + priority models."""
    redacted = redact_pii(text).redacted_text
    model_name = bundle["selected_model_name"]
    clf = bundle["models"][model_name]
    pri_clf = bundle["priority_model"]

    probs = clf.predict_proba([redacted])[0]
    classes = [str(c) for c in clf.classes_]
    ranked = sorted(
        [(TicketCategory(c), round(float(p), 4)) for c, p in zip(classes, probs, strict=True)],
        key=lambda item: item[1],
        reverse=True,
    )
    top_cat, top_conf = ranked[0]
    pri_pred = TicketPriority(str(pri_clf.predict([redacted])[0]))

    return ClassificationResult(
        redacted_text=redacted,
        predicted_category=top_cat,
        predicted_priority=pri_pred,
        confidence=top_conf,
        top_k=ranked[:3],
        model_name=model_name,
        model_version=bundle["model_version"],
        synthetic=True,
    )
