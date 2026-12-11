"""Group-aware splitting, feature pipeline, 4 classifiers, and verified persistence."""

from __future__ import annotations

import hashlib
import json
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
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ticketrouter.models import (
    ClassificationResult,
    SyntheticTicket,
    TicketCategory,
    TicketPriority,
)
from ticketrouter.redaction import redact_pii

MODEL_FORMAT_VERSION = "1.0.0"

_KEYWORD_RULES: dict[str, tuple[str, ...]] = {
    TicketCategory.SECURITY_INCIDENT.value: (
        "leaked", "phishing", "xss", "takeover", "suspicious", "unauthorized", "breach", "token",
    ),
    TicketCategory.BILLING.value: (
        "invoice", "charged", "refund", "billing", "payment", "receipt", "subscription", "prorate",
    ),
    TicketCategory.TECHNICAL_ISSUE.value: (
        "500", "crash", "crashes", "timeout", "latency", "webhook", "importerror", "blank", "bug",
    ),
    TicketCategory.ACCOUNT_ACCESS.value: (
        "2fa", "sso", "saml", "password", "unlock", "locked", "forbidden", "invitation", "login",
    ),
    TicketCategory.SHIPPING_DELIVERY.value: (
        "transit", "shipment", "parcel", "delivery", "customs", "tracking", "warehouse", "crushed",
    ),
    TicketCategory.FEATURE_REQUEST.value: (
        "dark theme", "roadmap", "would love", "could you add", "bulk csv", "slack digest", "feature",
    ),
    TicketCategory.GENERAL_INQUIRY.value: (
        "pricing", "soc 2", "support hours", "academic", "regions", "onboarding", "difference",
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
    test_size: float = 0.25,
    val_size: float = 0.20,
) -> GroupSplitData:
    """Split tickets strictly by group_id, stratified by each group's primary category."""
    from collections import Counter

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
        n_test = max(1, int(round(n * test_size)))
        n_val = max(1, int(round((n - n_test) * val_size)))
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
    return GroupSplitData(train=train, val=val, test=test)


def build_tfidf_union(mode: str = "word_char") -> FeatureUnion:
    """Create TF-IDF feature extractor (word + char n-grams, word-only, or char-only)."""
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        max_features=8000,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=2,
        max_features=12000,
    )
    if mode == "word":
        return FeatureUnion([("word", word_vec)])
    if mode == "char":
        return FeatureUnion([("char", char_vec)])
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def _redact_texts(tickets: list[SyntheticTicket]) -> list[str]:
    return [redact_pii(t.text).redacted_text for t in tickets]


def train_models(
    split: GroupSplitData,
    seed: int = 42,
    feature_mode: str = "word_char",
) -> dict[str, Any]:
    """Fit all 4 category models + priority model on TRAIN only; tune on TRAIN/VAL only."""
    x_train = _redact_texts(split.train)
    y_train = [t.category.value for t in split.train]
    g_train = np.array([t.group_id for t in split.train])
    y_train_pri = [t.priority.value for t in split.train]

    x_val = _redact_texts(split.val)
    y_val = np.array([t.category.value for t in split.val])

    # 1. Majority baseline
    dummy_model = DummyClassifier(strategy="most_frequent")
    dummy_model.fit(x_train, y_train)

    # 2. Keyword rule baseline
    keyword_model = KeywordRuleClassifier()
    keyword_model.fit(x_train, y_train)

    # 3. TF-IDF + LogisticRegression (group-CV C selection on TRAIN only)
    best_c = 2.0
    best_cv = -1.0
    n_splits = min(3, len(set(g_train)))
    gkf = GroupKFold(n_splits=n_splits)
    for cand_c in (0.5, 1.0, 2.0, 4.0):
        cand_pipe = Pipeline(
            [
                ("features", build_tfidf_union(feature_mode)),
                ("clf", LogisticRegression(C=cand_c, max_iter=1000, random_state=seed)),
            ]
        )
        scores = cross_val_score(
            cand_pipe, x_train, y_train, groups=g_train, cv=gkf, scoring="f1_macro"
        )
        mean_score = float(np.mean(scores))
        if mean_score > best_cv:
            best_cv = mean_score
            best_c = cand_c

    logreg_pipe = Pipeline(
        [
            ("features", build_tfidf_union(feature_mode)),
            ("clf", LogisticRegression(C=best_c, max_iter=1000, random_state=seed)),
        ]
    )
    logreg_pipe.fit(x_train, y_train)

    # 4. TF-IDF + Calibrated LinearSVC
    svc_pipe = Pipeline(
        [
            ("features", build_tfidf_union(feature_mode)),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(C=1.0, random_state=seed),
                    cv=min(3, len(set(y_train))),
                    method="sigmoid",
                ),
            ),
        ]
    )
    svc_pipe.fit(x_train, y_train)

    # Priority model (TF-IDF + LogisticRegression)
    priority_pipe = Pipeline(
        [
            ("features", build_tfidf_union(feature_mode)),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
        ]
    )
    priority_pipe.fit(x_train, y_train_pri)

    # Choose best primary model + confidence threshold on VALIDATION only
    candidates = {
        "tfidf_logreg": logreg_pipe,
        "tfidf_calibrated_svc": svc_pipe,
    }
    best_name = "tfidf_logreg"
    best_val_acc = -1.0
    for name, mdl in candidates.items():
        preds = mdl.predict(x_val)
        acc = float(np.mean(preds == y_val))
        if acc > best_val_acc:
            best_val_acc = acc
            best_name = name

    primary = candidates[best_name]
    val_probs = np.max(primary.predict_proba(x_val), axis=1)
    val_correct = (primary.predict(x_val) == y_val).astype(float)

    # Pick highest threshold in [0.35..0.75] that keeps accepted val accuracy >= 0.90
    selected_threshold = 0.50
    for thr in np.linspace(0.75, 0.35, num=9):
        mask = val_probs >= thr
        if int(mask.sum()) >= max(5, int(0.3 * len(x_val))) and float(np.mean(val_correct[mask])) >= 0.90:
            selected_threshold = round(float(thr), 2)
            break

    return {
        "models": {
            "dummy_majority": dummy_model,
            "keyword_rules": keyword_model,
            "tfidf_logreg": logreg_pipe,
            "tfidf_calibrated_svc": svc_pipe,
        },
        "selected_model_name": best_name,
        "priority_model": priority_pipe,
        "validation_threshold": selected_threshold,
        "best_logreg_c": best_c,
        "seed": seed,
        "model_version": MODEL_FORMAT_VERSION,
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
