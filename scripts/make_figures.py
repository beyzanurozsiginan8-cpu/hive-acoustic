"""make_figures.py — generate the three figures for the paper.

First run: re-runs both models (random forest on MFCC, CNN on log-mel) under
both protocols, capturing per-hive detail, and saves results_figures.json.
Later runs: if results_figures.json already exists, it RE-PLOTS from the saved
numbers instantly (no multi-minute recompute). Delete that file to recompute.

Outputs (in artifacts/):
  fig1_model_comparison.png   seen vs cross-hive macro-F1, RF vs CNN, error bars
  fig2_cnn_confusion.png      CNN seen-hive confusion matrix
  fig3_per_hive.png           per-held-out-hive accuracy, single-state hives flagged

Usage:
    python -m scripts.make_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold

import torch
import torch.nn as nn

from src.config import load_config
from src.audio import load_audio, segment
from src.features import mfcc_summary, log_mel_spectrogram

SEED = 42
EPOCHS = 12
BATCH = 32
RF_COLOR = "#4C72B0"
CNN_COLOR = "#DD8452"


# ----------------------------- feature building -----------------------------
def build_features(manifest, cfg):
    a, f = cfg["audio"], cfg["features"]
    mfcc, specs, y, hive, rec = [], [], [], [], []
    target_frames = None
    for i, row in manifest.reset_index(drop=True).iterrows():
        try:
            wav = load_audio(row["file"], a["sample_rate"], a["mono"])
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {row['file']}: {e}")
            continue
        for clip in segment(wav, a["sample_rate"], a["segment_seconds"], a["segment_overlap"]):
            mfcc.append(mfcc_summary(clip, a["sample_rate"], f["n_mfcc"], f["n_fft"],
                                    f["hop_length"], f["use_deltas"]))
            S = log_mel_spectrogram(clip, a["sample_rate"], f["n_mels"],
                                    f["n_fft"], f["hop_length"])
            if target_frames is None:
                target_frames = S.shape[1]
            if S.shape[1] < target_frames:
                S = np.pad(S, ((0, 0), (0, target_frames - S.shape[1])), mode="edge")
            else:
                S = S[:, :target_frames]
            specs.append(S.astype(np.float32))
            y.append(row["label"]); hive.append(row["hive_id"]); rec.append(f"rec{i}")
    return np.vstack(mfcc), np.stack(specs)[:, None, :, :], np.array(y), np.array(hive), np.array(rec)


# ----------------------------- models -----------------------------
def rf():
    return RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                  class_weight="balanced", random_state=SEED)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        return self.head(self.net(x).flatten(1))


def dev():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def cnn_train_predict(Xtr, ytr, Xte, device):
    mu, sd = Xtr.mean(), Xtr.std() + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    counts = np.bincount(ytr, minlength=2)
    w = torch.tensor((counts.sum() / (2 * np.maximum(counts, 1))).astype(np.float32), device=device)
    torch.manual_seed(SEED)
    m = SmallCNN().to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lossfn = nn.CrossEntropyLoss(weight=w)
    Xt = torch.tensor(Xtr, device=device); yt = torch.tensor(ytr, dtype=torch.long, device=device)
    m.train(); n = len(Xt)
    for _ in range(EPOCHS):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            opt.zero_grad(); lossfn(m(Xt[idx]), yt[idx]).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return m(torch.tensor(Xte, device=device)).argmax(1).cpu().numpy()


def _fit_predict(kind, Xtr, ytr, Xte, device):
    if kind == "rf":
        m = rf(); m.fit(Xtr, ytr); return m.predict(Xte)
    return cnn_train_predict(Xtr, ytr, Xte, device)


def eval_model(kind, X, y_idx, hive, rec, device=None):
    n = min(5, len(np.unique(rec)))
    sgkf = StratifiedGroupKFold(n_splits=max(2, n), shuffle=True, random_state=SEED)
    seen_f1, seen_true, seen_pred = [], [], []
    for tr, te in sgkf.split(X, y_idx, rec):
        if len(np.unique(y_idx[tr])) < 2:
            continue
        pred = _fit_predict(kind, X[tr], y_idx[tr], X[te], device)
        seen_f1.append(f1_score(y_idx[te], pred, average="macro", zero_division=0))
        seen_true.extend(y_idx[te]); seen_pred.extend(pred)

    per_hive, cross_f1 = {}, []
    for tr, te in LeaveOneGroupOut().split(X, y_idx, hive):
        if len(np.unique(y_idx[tr])) < 2:
            continue
        h = hive[te][0]
        pred = _fit_predict(kind, X[tr], y_idx[tr], X[te], device)
        per_hive[h] = {"accuracy": float(accuracy_score(y_idx[te], pred)),
                       "macro_f1": float(f1_score(y_idx[te], pred, average="macro", zero_division=0))}
        cross_f1.append(per_hive[h]["macro_f1"])

    cm = confusion_matrix(seen_true, seen_pred).tolist()
    return {"seen_f1_mean": float(np.mean(seen_f1)), "seen_f1_sd": float(np.std(seen_f1)),
            "cross_f1_mean": float(np.mean(cross_f1)), "cross_f1_sd": float(np.std(cross_f1)),
            "per_hive": per_hive, "seen_confusion": cm}


# ----------------------------- figures -----------------------------
def fig_comparison(rf_r, cnn_r, out):
    groups = ["Seen-hive\n(heard in training)", "Cross-hive\n(never heard)"]
    rf_vals = [rf_r["seen_f1_mean"], rf_r["cross_f1_mean"]]
    rf_err = [rf_r["seen_f1_sd"], rf_r["cross_f1_sd"]]
    cnn_vals = [cnn_r["seen_f1_mean"], cnn_r["cross_f1_mean"]]
    cnn_err = [cnn_r["seen_f1_sd"], cnn_r["cross_f1_sd"]]
    x = np.arange(2); w = 0.35
    fig, ax = plt.subplots(figsize=(6, 4.2))
    b1 = ax.bar(x - w/2, rf_vals, w, yerr=rf_err, capsize=4, label="Random forest (MFCC)", color=RF_COLOR)
    b2 = ax.bar(x + w/2, cnn_vals, w, yerr=cnn_err, capsize=4, label="CNN (log-mel)", color=CNN_COLOR)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1.0)
    ax.set_title("Queen-state detection: known vs unseen hives")
    ax.axhline(0.5, ls="--", lw=0.8, color="grey", alpha=0.7)
    ax.text(1.4, 0.51, "chance", fontsize=8, color="grey")
    for bars, vals in ((b1, rf_vals), (b2, cnn_vals)):
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.legend(frameon=False, fontsize=9); fig.tight_layout()
    fig.savefig(out, dpi=150); plt.close(fig)


def fig_confusion(cnn_r, labels, out):
    cm = np.array(cnn_r["seen_confusion"])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("CNN confusion matrix (seen-hive)")
    thr = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black", fontsize=13)
    fig.colorbar(im, fraction=0.046, pad=0.04); fig.tight_layout()
    fig.savefig(out, dpi=150); plt.close(fig)


def fig_per_hive(rf_r, cnn_r, single_state, out):
    all_hives = sorted(set(rf_r["per_hive"]) | set(cnn_r["per_hive"]))
    both = sorted(h for h in all_hives if h not in single_state)
    singles = sorted(h for h in all_hives if h in single_state)
    order = both + singles
    rf_acc = [rf_r["per_hive"].get(h, {}).get("accuracy", 0.0) for h in order]
    cnn_acc = [cnn_r["per_hive"].get(h, {}).get("accuracy", 0.0) for h in order]
    x = np.arange(len(order)); w = 0.38

    fig, ax = plt.subplots(figsize=(7.5, 4.4))

    # shade the single-state region so it reads as "different"
    if singles:
        ax.axvspan(len(both) - 0.5, len(order) - 0.5, color="0.92", zorder=0)
        ax.text(len(both) + (len(singles) - 1) / 2, 0.97, "single-state hives",
                ha="center", va="top", fontsize=8, color="0.4")
    if both:
        ax.text((len(both) - 1) / 2, 0.97, "both states present",
                ha="center", va="top", fontsize=8, color="0.4")

    for i, (rv, cv, h) in enumerate(zip(rf_acc, cnn_acc, order)):
        single = h in single_state
        ax.bar(i - w/2, rv, w, color=RF_COLOR, alpha=0.4 if single else 1.0,
               hatch="//" if single else None, edgecolor="white")
        ax.bar(i + w/2, cv, w, color=CNN_COLOR, alpha=0.4 if single else 1.0,
               hatch="//" if single else None, edgecolor="white")

    # mean reference over BOTH-STATE hives only (the meaningful subset)
    if both:
        m = np.mean([cnn_r["per_hive"][h]["accuracy"] for h in both])
        ax.axhline(m, ls="--", lw=0.9, color=CNN_COLOR, alpha=0.8)
        ax.text(len(order) - 0.5, m + 0.01, f"CNN mean,\nboth-state = {m:.2f}",
                ha="right", va="bottom", fontsize=7.5, color=CNN_COLOR)

    ax.set_xticks(x); ax.set_xticklabels(order, rotation=20)
    ax.set_ylabel("Accuracy on held-out hive"); ax.set_ylim(0, 1.0)
    ax.set_title("Per-hive cross-hive performance")
    legend = [Patch(color=RF_COLOR, label="Random forest"),
              Patch(color=CNN_COLOR, label="CNN"),
              Patch(facecolor="0.6", hatch="//", alpha=0.5,
                    label="single-state hive\n(accuracy \u2260 discrimination)")]
    ax.legend(handles=legend, frameon=True, framealpha=0.9, fontsize=8,
              loc="center", bbox_to_anchor=(0.52, 0.62))
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


# ----------------------------- main -----------------------------
def main():
    cfg = load_config()
    art = cfg.path("artifacts"); art.mkdir(parents=True, exist_ok=True)
    cache = art / "results_figures.json"

    def _cache_ok(d):
        if not all(k in d for k in ("labels", "single_state_hives", "random_forest", "cnn")):
            return False
        return all("seen_confusion" in d[m] for m in ("random_forest", "cnn"))

    data = None
    if cache.exists():
        try:
            loaded = json.loads(cache.read_text())
            if _cache_ok(loaded):
                data = loaded
            else:
                print("Saved results are from an older version; recomputing once...")
        except Exception:  # noqa: BLE001
            data = None

    if data is not None:
        print(f"Using saved results in {cache.name} (delete it to recompute).")
        rf_r, cnn_r = data["random_forest"], data["cnn"]
        labels = data["labels"]; single_state = set(data["single_state_hives"])
    else:
        device = dev(); print(f"Device: {device}")
        manifest = pd.read_csv(cfg.path("manifest"))
        print(f"Manifest: {len(manifest)} files, {manifest['hive_id'].nunique()} hives")
        print("Building features (slow)...")
        X_mfcc, X_spec, y, hive, rec = build_features(manifest, cfg)
        labels = sorted(np.unique(y).tolist())
        cls = {c: i for i, c in enumerate(labels)}
        y_idx = np.array([cls[c] for c in y])
        # which hives have only one queen state?
        single_state = {h for h in np.unique(hive) if len(set(y[hive == h])) < 2}
        print(f"Segments: {len(y)} | hives: {len(np.unique(hive))} | "
              f"single-state: {sorted(single_state)}")
        print("Evaluating random forest...")
        rf_r = eval_model("rf", X_mfcc, y_idx, hive, rec)
        print("Evaluating CNN (slow part)...")
        cnn_r = eval_model("cnn", X_spec, y_idx, hive, rec, device)
        cache.write_text(json.dumps({"labels": labels,
                                     "single_state_hives": sorted(single_state),
                                     "random_forest": rf_r, "cnn": cnn_r}, indent=2))

    fig_comparison(rf_r, cnn_r, art / "fig1_model_comparison.png")
    fig_confusion(cnn_r, labels, art / "fig2_cnn_confusion.png")
    fig_per_hive(rf_r, cnn_r, single_state, art / "fig3_per_hive.png")
    print(f"\nSaved 3 figures to {art}")


if __name__ == "__main__":
    main()
