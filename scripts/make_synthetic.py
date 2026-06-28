"""make_synthetic.py — generate a tiny fake dataset so you can run the whole
pipeline before downloading anything. Two classes with deliberately different
spectral content across several 'hives', so a real signal exists to learn.

This is a smoke test of the machinery, NOT science. Replace data/raw with a
real dataset when you're ready.

Usage:
    python -m scripts.make_synthetic
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 22050
DUR = 20.0          # seconds per recording
N_HIVES = 6
RECS_PER_HIVE = 3


def _tone(freqs, dur, sr, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, dur, int(dur * sr), endpoint=False)
    y = sum(np.sin(2 * np.pi * f * t) for f in freqs)
    y += noise * rng.standard_normal(t.shape)
    return (y / np.max(np.abs(y))).astype(np.float32)


def main():
    root = Path("data/raw")
    seed = 0
    for h in range(1, N_HIVES + 1):
        # Each hive gets a slightly different timbre (mimics hive variation),
        # but the queenright/queenless contrast is consistent across hives.
        base = 180 + 12 * h
        for label, freqs in [
            ("queenright", [base, base * 2.0, base * 3.1]),    # richer harmonics
            ("queenless", [base * 0.85, base * 1.5]),          # duller, lower
        ]:
            d = root / f"hive_{h}" / label
            d.mkdir(parents=True, exist_ok=True)
            for r in range(RECS_PER_HIVE):
                seed += 1
                y = _tone(freqs, DUR, SR, seed=seed)
                sf.write(d / f"hive_{h}_{label}_{r}.wav", y, SR)
    print(f"Synthetic data in {root.resolve()}: "
          f"{N_HIVES} hives x 2 classes x {RECS_PER_HIVE} recordings")


if __name__ == "__main__":
    main()
