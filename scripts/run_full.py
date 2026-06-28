"""run_full.py — report BOTH seen-hive and cross-hive performance.

Two questions, two evaluations:
  1. Seen-hive (held-out RECORDINGS): the model has heard each hive in training;
     we hold out whole recordings to test it. Answers "can it tell queen state
     at all?" Segments from a held-out recording never leak into training.
  2. Cross-hive (leave-one-hive-out): we hold out whole HIVES it has never heard.
     The honest generalization number.

The gap between the two is the research story: detecting queen state is doable;
transferring to an unheard hive is the open problem.

Usage:
    python -m scripts.run_full
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold

from src.config import load_config
from src.audio import load_audio, segment
from src.features import mfcc_summary
from src import metrics


def build(manifest, cfg):
    a, f = cfg["audio"], cfg["features"]
    X, y, hive, rec = [], [], [], []
    for i, row in manifest.reset_index(drop=True).iterrows():
        try:
            wav = load_audio(row["file"], a["sample_rate"], a["mono"])
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {row['file']}: {e}")
            continue
        for clip in segment(wav, a["sample_rate"], a["segment_seconds"], a["segment_overlap"]):
            X.append(mfcc_summary(clip, a["sample_rate"], f["n_mfcc"], f["n_fft"],
                                  f["hop_length"], f["use_deltas"]))
            y.append(row["label"]); hive.append(row["hive_id"]); rec.append(f"rec{i}")
    return np.vstack(X), np.array(y), np.array(hive), np.array(rec)


def evaluate(X, y, groups, splitter, name):
    per, tt, pp = [], [], []
    for tr, te in splitter.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        m = RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                   class_weight="balanced", random_state=42)
        m.fit(X[tr], y[tr])
        pr = m.predict(X[te])
        per.append(metrics.fold_scores(y[te], pr)); tt.extend(y[te]); pp.extend(pr)
    s = metrics.summarize(per)
    print(f"\n=== {name} ===")
    print(f"  accuracy : {s['accuracy_mean']:.3f} ± {s['accuracy_std']:.3f}")
    print(f"  macro-F1 : {s['macro_f1_mean']:.3f} ± {s['macro_f1_std']:.3f}")
    return s, tt, pp


def main():
    cfg = load_config()
    manifest = pd.read_csv(cfg.path("manifest"))
    print(f"Manifest: {len(manifest)} files, {manifest['hive_id'].nunique()} hives")
    print("Extracting features (slow the first time)...")
    X, y, hive, rec = build(manifest, cfg)
    labels = sorted(np.unique(y).tolist())
    print(f"Segments: {len(y)} | hives: {len(np.unique(hive))} | "
          f"recordings: {len(np.unique(rec))}")

    # 1. Seen-hive: hold out recordings (segments stay with their recording)
    n = min(5, len(np.unique(rec)))
    sgkf = StratifiedGroupKFold(n_splits=max(2, n), shuffle=True, random_state=42)
    s_seen, tt, pp = evaluate(X, y, rec, sgkf, "Seen-hive (held-out recordings)")
    print(metrics.full_report(tt, pp, labels))

    # 2. Cross-hive: leave one hive out
    s_cross, _, _ = evaluate(X, y, hive, LeaveOneGroupOut(),
                             "Cross-hive (leave-one-hive-out)")

    gap = s_seen["macro_f1_mean"] - s_cross["macro_f1_mean"]
    print(f"\nGeneralization gap (macro-F1): {gap:.3f}")
    print("  High seen-hive means the model DOES learn queen state.")
    print("  Lower cross-hive means transferring to an unheard hive is the open")
    print("  challenge — and that gap is exactly what your project is about.")


if __name__ == "__main__":
    main()
