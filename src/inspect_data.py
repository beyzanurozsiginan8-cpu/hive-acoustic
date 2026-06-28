"""inspect_data.py — run this FIRST, after unzipping a dataset into data/raw.

It prints the folder tree and a sample of audio filenames so you can set the
correct `labeling.patterns` and `hive_id_pattern` in config.yaml. No dataset
ships with identical naming, so this 30-second look saves you guesswork.

Usage:
    python -m src.inspect_data            # uses paths.raw_dir from config
    python -m src.inspect_data some/dir   # or point at any folder
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from .config import load_config

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3"}


def audio_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTS)


def main(target: str | None = None) -> None:
    cfg = load_config()
    root = Path(target).resolve() if target else cfg.path("raw_dir")
    if not root.exists():
        print(f"[!] {root} does not exist yet. Download + unzip a dataset there.")
        return

    files = audio_files(root)
    print(f"Root: {root}")
    print(f"Audio files found: {len(files)}\n")
    if not files:
        print("[!] No audio files. Check the unzip location.")
        return

    # Extension breakdown
    exts = Counter(p.suffix.lower() for p in files)
    print("Extensions:", dict(exts), "\n")

    # Folder breakdown (one level under root) — often the label or hive grouping
    top = Counter(
        p.relative_to(root).parts[0] if len(p.relative_to(root).parts) > 1 else "<root>"
        for p in files
    )
    print("Top-level folders (file counts):")
    for name, n in top.most_common(20):
        print(f"  {name:<40} {n}")
    print()

    # Sample filenames — this is what you write regex against
    print("Sample paths (first 15):")
    for p in files[:15]:
        print("  ", p.relative_to(root))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
