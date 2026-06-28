"""audio.py — load, normalize, and segment audio deterministically.

The same code path runs at train time and (later) at inference time, so a
phone recording is treated identically to a dataset file.
"""
from __future__ import annotations

import numpy as np
import librosa


def load_audio(path: str, sample_rate: int, mono: bool = True) -> np.ndarray:
    """Load -> mono -> resample to sample_rate. Returns float32 in [-1, 1]."""
    y, _ = librosa.load(path, sr=sample_rate, mono=mono)
    if y.size == 0:
        return y.astype(np.float32)
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak  # peak-normalize; removes gross loudness differences
    return y.astype(np.float32)


def segment(
    y: np.ndarray,
    sample_rate: int,
    segment_seconds: float,
    overlap: float = 0.0,
) -> list[np.ndarray]:
    """Split a waveform into fixed-length clips with optional overlap.

    Clips shorter than the window are dropped (no zero-padding artefacts).
    """
    win = int(round(segment_seconds * sample_rate))
    if win <= 0 or y.size < win:
        return [y] if y.size >= win else []
    hop = max(1, int(round(win * (1.0 - overlap))))
    clips = []
    for start in range(0, y.size - win + 1, hop):
        clips.append(y[start : start + win])
    return clips
