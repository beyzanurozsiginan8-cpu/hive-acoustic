"""build_manifest.py — turn a folder of audio into data/manifest.csv.

Output columns: file, label, hive_id
Everything downstream consumes the manifest, so the messy dataset-specific
parsing lives here and nowhere else. Run inspect_data.py first, then tune the
patterns in config.yaml, then run this.

Usage:
    python -m src.build_manifest
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .config import load_config
from .inspect_data import audio_files


def _match_label(path_str: str, patterns: dict[str, list[str]]) -> str | None:
    for label, regexes in patterns.items():
        for rx in regexes:
            if re.search(rx, path_str):
                return label
    return None


def _hive_id(path: Path, root: Path, rx: str | None) -> str:
    if rx:
        m = re.search(rx, str(path))
        if m:
            return m.group(1).lower().replace(" ", "").replace("-", "_")
    # Fallback: immediate parent folder name — a sane default grouping.
    parent = path.parent.relative_to(root)
    return str(parent).replace("/", "_") or "root"


def build_from_regex(cfg) -> pd.DataFrame:
    root = cfg.path("raw_dir")
    lab = cfg["labeling"]
    rows = []
    for p in audio_files(root):
        label = _match_label(str(p), lab["patterns"])
        if label is None:
            continue  # unlabeled files are skipped, not guessed
        rows.append(
            {
                "file": str(p),
                "label": label,
                "hive_id": _hive_id(p, root, lab.get("hive_id_pattern")),
            }
        )
    return pd.DataFrame(rows)


def build_from_csv(cfg) -> pd.DataFrame:
    lab = cfg["labeling"]
    df = pd.read_csv(cfg.root / lab["label_csv"])
    needed = {"file", "label", "hive_id"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"label_csv missing columns: {missing}")
    return df[["file", "label", "hive_id"]]


def main() -> None:
    cfg = load_config()
    strategy = cfg["labeling"]["strategy"]
    df = build_from_csv(cfg) if strategy == "csv" else build_from_regex(cfg)

    if df.empty:
        print("[!] Manifest is empty. Your label patterns matched nothing.")
        print("    Run `python -m src.inspect_data` and fix config.yaml patterns.")
        return

    out = cfg.path("manifest")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Wrote {out}  ({len(df)} files)")
    print("\nLabel counts:")
    print(df["label"].value_counts().to_string())
    print("\nHives (groups):", df["hive_id"].nunique())
    print(df.groupby(["hive_id", "label"]).size().to_string())


if __name__ == "__main__":
    main()
