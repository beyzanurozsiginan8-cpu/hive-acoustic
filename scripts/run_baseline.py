"""run_baseline.py — end-to-end entry point.

Reads data/manifest.csv, extracts features, runs the hive-aware baseline,
saves metrics to artifacts/baseline_metrics.json.

Usage:
    python -m scripts.run_baseline
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.dataset import build_xy
from src import baseline


def main():
    cfg = load_config()
    manifest_path = cfg.path("manifest")
    if not manifest_path.exists():
        print(f"[!] {manifest_path} not found. Run `python -m src.build_manifest` first.")
        return

    manifest = pd.read_csv(manifest_path)
    print(f"Manifest: {len(manifest)} files, {manifest['hive_id'].nunique()} hives, "
          f"labels={sorted(manifest['label'].unique())}\n")

    print("Extracting features (this is the slow part the first time)...")
    X, y, groups = build_xy(manifest, cfg)

    result = baseline.run(X, y, groups, cfg)

    out = cfg.path("artifacts") / "baseline_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
