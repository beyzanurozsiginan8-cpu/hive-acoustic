"""fetch_subset.py — download a richer real subset from Zenodo.

Focus: more recordings from the two NU-Hive colonies that have BOTH queen
states (hive1, hive3), so the model has real both-state contrast to learn from.
Files already present are skipped, so this only fetches what you don't have yet.

Usage:
    python -m scripts.fetch_subset
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import requests

BASE = "https://zenodo.org/records/1321278/files/"

FILES = [
    # --- NU-Hive colony 1: queen PRESENT (multiple recordings) ---
    "Hive1_12_06_2018_QueenBee_H1_audio___15_00_00.wav",
    "Hive1_12_06_2018_QueenBee_H1_audio___15_10_00.wav",
    "Hive1_12_06_2018_QueenBee_H1_audio___15_20_00.wav",
    "Hive1_12_06_2018_QueenBee_H1_audio___16_00_00.wav",
    # --- NU-Hive colony 1: queen ABSENT (multiple recordings) ---
    "Hive1_31_05_2018_NO_QueenBee_H1_audio___15_00_00.wav",
    "Hive1_31_05_2018_NO_QueenBee_H1_audio___15_10_00.wav",
    "Hive1_31_05_2018_NO_QueenBee_H1_audio___15_20_00.wav",
    # --- NU-Hive colony 3: queen PRESENT ---
    "Hive3_20_07_2017_QueenBee_H3_audio___06_10_00.wav",
    "Hive3_20_07_2017_QueenBee_H3_audio___06_20_00.wav",
    # --- NU-Hive colony 3: queen ABSENT ---
    "Hive3_12_07_2017_NO_QueenBee_H3_audio___15_00_00.wav",
    "Hive3_15_07_2017_NO_QueenBee_H3_audio___06_10_00.wav",
    "Hive3_15_07_2017_NO_QueenBee_H3_audio___06_30_00.wav",
    # --- OSBH colonies (one state each, adds hive variety) ---
    "CF003 - Active - Day - (214).wav",
    "CF001 - Missing Queen - Day -.mp3",
    "CJ001 - Missing Queen - Day -  (100).wav",
    "GH001 - Active - Day - 141022_0659_0751.mp3",
]


def main():
    out = Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    ok, skipped, failed = 0, 0, []
    for name in FILES:
        dest = out / name
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"  have   {name}")
            skipped += 1
            ok += 1
            continue
        url = BASE + quote(name, safe="()") + "?download=1"
        try:
            print(f"  get    {name} ...", flush=True)
            with requests.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"  [fail] {name}: {e}")
            failed.append(name)
            if dest.exists():
                dest.unlink()

    print(f"\nReady: {ok}/{len(FILES)} files in {out.resolve()} "
          f"({skipped} already had, {ok - skipped} newly downloaded)")
    if failed:
        print("Failed (run still works on the rest):")
        for n in failed:
            print("  -", n)


if __name__ == "__main__":
    main()
