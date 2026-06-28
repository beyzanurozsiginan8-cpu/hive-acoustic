"""run_cnn.py — small CNN on log-mel spectrograms, same two protocols as run_full.

Instead of MFCC summary -> random forest, this builds a log-mel spectrogram per
segment and trains a small convolutional network. The spectrogram keeps the
time-frequency structure that the MFCC averaging discarded.

Evaluated identically to run_full so the numbers are directly comparable:
  1. Seen-hive  (held-out recordings)
  2. Cross-hive (leave-one-hive-out)

CPU-only is fine; the net is tiny. Uses Apple-Silicon GPU (MPS) automatically
if available.

Usage:
    python -m scripts.run_cnn
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from src.config import load_config
from src.audio import load_audio, segment
from src.features import log_mel_spectrogram

SEED = 42
EPOCHS = 12
BATCH = 32


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build(manifest, cfg):
    """Return spectrograms X (N,1,n_mels,frames), labels, hive + recording ids."""
    a, f = cfg["audio"], cfg["features"]
    specs, y, hive, rec = [], [], [], []
    target_frames = None
    for i, row in manifest.reset_index(drop=True).iterrows():
        try:
            wav = load_audio(row["file"], a["sample_rate"], a["mono"])
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {row['file']}: {e}")
            continue
        for clip in segment(wav, a["sample_rate"], a["segment_seconds"], a["segment_overlap"]):
            S = log_mel_spectrogram(clip, a["sample_rate"], f["n_mels"],
                                    f["n_fft"], f["hop_length"])
            if target_frames is None:
                target_frames = S.shape[1]
            # pad/crop to a fixed width so all spectrograms stack
            if S.shape[1] < target_frames:
                S = np.pad(S, ((0, 0), (0, target_frames - S.shape[1])), mode="edge")
            else:
                S = S[:, :target_frames]
            specs.append(S.astype(np.float32))
            y.append(row["label"]); hive.append(row["hive_id"]); rec.append(f"rec{i}")
    X = np.stack(specs)[:, None, :, :]  # add channel dim
    return X, np.array(y), np.array(hive), np.array(rec)


class SmallCNN(nn.Module):
    def __init__(self, n_mels, frames):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        return self.head(self.net(x).flatten(1))


def normalize(train_X, *others):
    mu, sd = train_X.mean(), train_X.std() + 1e-6
    return [(a - mu) / sd for a in (train_X, *others)]


def train_eval(Xtr, ytr, Xte, dev, n_mels, frames, class_weight):
    torch.manual_seed(SEED)
    model = SmallCNN(n_mels, frames).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    w = torch.tensor(class_weight, dtype=torch.float32, device=dev)
    lossfn = nn.CrossEntropyLoss(weight=w)

    Xtr_t = torch.tensor(Xtr, device=dev)
    ytr_t = torch.tensor(ytr, dtype=torch.long, device=dev)
    model.train()
    n = len(Xtr_t)
    for _ in range(EPOCHS):
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            opt.zero_grad()
            loss = lossfn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xte, device=dev)).argmax(1).cpu().numpy()
    return pred


def run_protocol(X, y_idx, groups, splitter, name, dev, n_mels, frames, classes):
    accs, f1s, tt, pp = [], [], [], []
    for tr, te in splitter.split(X, y_idx, groups):
        if len(np.unique(y_idx[tr])) < 2:
            continue
        Xtr, Xte = normalize(X[tr], X[te])
        # inverse-frequency class weights from the training split
        counts = np.bincount(y_idx[tr], minlength=2)
        cw = (counts.sum() / (2 * np.maximum(counts, 1))).astype(np.float32)
        pred = train_eval(Xtr, y_idx[tr], Xte, dev, n_mels, frames, cw)
        accs.append(accuracy_score(y_idx[te], pred))
        f1s.append(f1_score(y_idx[te], pred, average="macro", zero_division=0))
        tt.extend(y_idx[te]); pp.extend(pred)
    print(f"\n=== {name} ===")
    print(f"  accuracy : {np.mean(accs):.3f} ± {np.std(accs):.3f}")
    print(f"  macro-F1 : {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")
    return float(np.mean(f1s)), tt, pp


def main():
    cfg = load_config()
    dev = device()
    print(f"Device: {dev}")
    manifest = pd.read_csv(cfg.path("manifest"))
    print(f"Manifest: {len(manifest)} files, {manifest['hive_id'].nunique()} hives")
    print("Building spectrograms (slow the first time)...")
    X, y, hive, rec = build(manifest, cfg)

    classes = sorted(np.unique(y).tolist())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[c] for c in y])
    n_mels, frames = X.shape[2], X.shape[3]
    print(f"Spectrograms: {X.shape} | hives: {len(np.unique(hive))} | "
          f"recordings: {len(np.unique(rec))}")

    n = min(5, len(np.unique(rec)))
    sgkf = StratifiedGroupKFold(n_splits=max(2, n), shuffle=True, random_state=SEED)
    f1_seen, tt, pp = run_protocol(X, y_idx, rec, sgkf,
                                   "Seen-hive (held-out recordings)", dev, n_mels, frames, classes)
    print(confusion_matrix(tt, pp))
    print(classification_report(tt, pp, target_names=classes, zero_division=0))

    f1_cross, _, _ = run_protocol(X, y_idx, hive, LeaveOneGroupOut(),
                                  "Cross-hive (leave-one-hive-out)", dev, n_mels, frames, classes)

    print(f"\nGeneralization gap (macro-F1): {f1_seen - f1_cross:.3f}")
    print("Compare these to your random-forest numbers from run_full.")


if __name__ == "__main__":
    main()
