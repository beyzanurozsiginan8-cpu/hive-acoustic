"""dataset.py — manifest -> (X, y, groups) for the baseline.

Each audio file is segmented; every segment becomes one row. Crucially, each
segment inherits its file's `hive_id` as the group, so the splitter can keep an
entire hive on one side of train/test. This is what prevents the inflated
accuracy that leakage produces.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .audio import load_audio, segment
from .features import mfcc_summary


def build_xy(manifest: pd.DataFrame, cfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = cfg["audio"]
    f = cfg["features"]
    X, y, groups = [], [], []

    for _, row in manifest.iterrows():
        try:
            wav = load_audio(row["file"], a["sample_rate"], a["mono"])
        except Exception as e:  # noqa: BLE001 — skip unreadable files, report once
            print(f"  [skip] {row['file']}: {e}")
            continue
        clips = segment(wav, a["sample_rate"], a["segment_seconds"], a["segment_overlap"])
        for clip in clips:
            X.append(
                mfcc_summary(
                    clip, a["sample_rate"], f["n_mfcc"], f["n_fft"],
                    f["hop_length"], f["use_deltas"],
                )
            )
            y.append(row["label"])
            groups.append(row["hive_id"])

    if not X:
        raise RuntimeError("No segments produced. Check audio paths / segment length.")
    return np.vstack(X), np.array(y), np.array(groups)
