"""metrics.py — evaluation helpers focused on the honest numbers.

Accuracy alone is misleading under class imbalance, so we lead with macro-F1
and per-class precision/recall, and aggregate a confusion matrix across folds.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def fold_scores(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def summarize(per_fold: list[dict]) -> dict:
    out = {}
    for key in ("accuracy", "macro_f1"):
        vals = np.array([f[key] for f in per_fold], dtype=float)
        out[f"{key}_mean"] = float(vals.mean())
        out[f"{key}_std"] = float(vals.std())
    return out


def full_report(y_true, y_pred, labels) -> str:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rep = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    lines = ["Confusion matrix (rows=true, cols=pred):", "labels: " + ", ".join(labels)]
    lines += ["  " + " ".join(f"{v:5d}" for v in r) for r in cm]
    lines += ["", rep]
    return "\n".join(lines)
