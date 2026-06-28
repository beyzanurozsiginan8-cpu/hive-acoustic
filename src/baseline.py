"""baseline.py — classical baseline with HIVE-AWARE cross-validation.

The headline protocol is Leave-One-Hive-Out: train on all hives but one, test on
the held-out hive, rotate. This measures generalization to an unheard hive,
which is the only number that matters for a real product. The within-vs-cross
gap is the research finding.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold

from . import metrics


def make_model(name: str, random_state: int):
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, random_state=random_state, n_jobs=-1, class_weight="balanced"
        )
    if name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        )
    if name == "svm":
        return make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", class_weight="balanced", random_state=random_state),
        )
    raise ValueError(f"unknown model: {name}")


def _splitter(cfg, groups):
    b = cfg["baseline"]
    if b["cv"] == "leave_one_hive_out":
        return LeaveOneGroupOut()
    n = min(b["n_splits"], len(np.unique(groups)))
    return StratifiedGroupKFold(n_splits=max(2, n), shuffle=True,
                                random_state=b["random_state"])


def run(X, y, groups, cfg) -> dict:
    b = cfg["baseline"]
    labels = sorted(np.unique(y).tolist())
    splitter = _splitter(cfg, groups)

    per_fold, all_true, all_pred = [], [], []
    n_groups = len(np.unique(groups))
    print(f"Model: {b['model']} | CV: {b['cv']} | hives: {n_groups} | "
          f"segments: {len(y)}\n")

    for i, (tr, te) in enumerate(splitter.split(X, y, groups), 1):
        # Guard: a held-out fold needs >1 class in train to be meaningful.
        if len(np.unique(y[tr])) < 2:
            continue
        model = make_model(b["model"], b["random_state"])
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        sc = metrics.fold_scores(y[te], pred)
        held = np.unique(groups[te])
        per_fold.append(sc)
        all_true.extend(y[te]); all_pred.extend(pred)
        print(f"  fold {i:>2}  held-out={held[0] if len(held)==1 else len(held)} "
              f"acc={sc['accuracy']:.3f}  macroF1={sc['macro_f1']:.3f}")

    summary = metrics.summarize(per_fold)
    print("\n=== Cross-hive (Leave-One-Hive-Out) summary ===")
    print(f"  accuracy : {summary['accuracy_mean']:.3f} ± {summary['accuracy_std']:.3f}")
    print(f"  macro-F1 : {summary['macro_f1_mean']:.3f} ± {summary['macro_f1_std']:.3f}")
    print("\n" + metrics.full_report(all_true, all_pred, labels))
    return {"summary": summary, "per_fold": per_fold, "labels": labels}
