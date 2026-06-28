"""features.py — acoustic features.

Two representations:
  log_mel_spectrogram(clip)  -> 2D (n_mels, frames)  : CNN input (later stage)
  mfcc_summary(clip)         -> 1D vector            : classical baseline input
"""
from __future__ import annotations

import numpy as np
import librosa


def log_mel_spectrogram(clip: np.ndarray, sr: int, n_mels: int,
                        n_fft: int, hop_length: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=clip, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    return librosa.power_to_db(mel, ref=np.max)


def mfcc_summary(clip: np.ndarray, sr: int, n_mfcc: int,
                n_fft: int, hop_length: int, use_deltas: bool = True) -> np.ndarray:
    """Per-clip MFCC reduced to mean+std over time (+ deltas).

    Time-summarizing keeps the baseline cheap and order-invariant — a solid
    floor to beat with the CNN later.
    """
    mfcc = librosa.feature.mfcc(
        y=clip, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
    feats = [mfcc.mean(axis=1), mfcc.std(axis=1)]
    if use_deltas:
        d1 = librosa.feature.delta(mfcc)
        d2 = librosa.feature.delta(mfcc, order=2)
        feats += [d1.mean(axis=1), d1.std(axis=1), d2.mean(axis=1), d2.std(axis=1)]
    return np.concatenate(feats).astype(np.float32)
