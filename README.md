# Hive Acoustic — queen-state baseline on public data

A small, honest pipeline that classifies **queenright vs queenless** from hive
audio, evaluated **leave-one-hive-out** so the score reflects generalization to
an unheard hive — not memorization. Runs entirely on public datasets. Your own
recordings, if and when you collect them, plug in later as a new test domain.

You do **not** need to collect any data to use this. That's the point.

---

## Setup (5 min)

```bash
pip install -r requirements.txt
```

## Smoke test first — prove it runs before downloading anything

```bash
python -m scripts.make_synthetic      # writes tiny fake data to data/raw
python -m src.build_manifest          # data/manifest.csv
python -m scripts.run_baseline        # leave-one-hive-out baseline
```

You should see a leave-one-hive-out summary and a confusion matrix. The fake
data is trivially separable (≈100%) — that only confirms the plumbing. Delete
`data/raw/*` before loading real data.

---

## Real data — the weekend run

### 1. Download a dataset into `data/raw/`
- **NU-Hive + OSBH subsets** (queenright/queenless, raw audio): Zenodo record
  `1321278` → https://zenodo.org/records/1321278
- **Smart Bee Colony Monitor** (queenright/queenless, 4 hives): on Kaggle
  ("Smart Bee Colony Monitor: Clips of Beehive Sounds").
- **UrBAN** (10 hives, 3000+ h, inspection-level queen status): richest option;
  see the Scientific Data 2025 paper's data-availability link.

Unzip so audio files land somewhere under `data/raw/`.

### 2. Inspect what you actually downloaded
```bash
python -m src.inspect_data
```
This prints the folder tree + sample filenames. Every dataset names things
differently, so look at the output and note how the label (queen/no-queen) and
the hive id appear in the paths.

### 3. Tune `config.yaml`
Edit `labeling.patterns` and `hive_id_pattern` to match what you saw.
Specific patterns must come **before** general ones (e.g. `queenless` before
`queen` — "queenless" contains "queen"). If the dataset ships a metadata CSV,
set `labeling.strategy: csv` and point `label_csv` at it (cols: `file,label,hive_id`).

### 4. Build the manifest and run
```bash
python -m src.build_manifest          # check the label + per-hive counts it prints
python -m scripts.run_baseline        # cross-hive baseline + saved metrics
```

Metrics land in `artifacts/baseline_metrics.json`.

---

## Why it's built this way

- **One manifest, one source of truth.** All dataset-specific mess lives in
  `build_manifest.py`; everything downstream reads `file,label,hive_id`.
- **Segments inherit their hive.** Each clip carries its parent recording's
  `hive_id` as a group.
- **Leave-One-Hive-Out CV.** Train on all hives but one, test on the held-out
  hive. A model split by *clip* instead of *hive* posts a glamorous, meaningless
  ~99% because near-duplicate clips leak across the split. Splitting by hive is
  the difference between a result and an artifact. The within-hive vs
  cross-hive gap is your actual research finding.
- **Macro-F1 + confusion matrix, not just accuracy** — the classes will be
  imbalanced and accuracy hides that.

## What comes next (already scaffolded for)
1. Swap the MFCC baseline for a small CNN on `log_mel_spectrogram` (in
   `features.py`) — same manifest, same splitter.
2. Add **leave-one-device-out** when you have phone recordings on multiple phones.
3. Add **your Anatolian recordings as a held-out domain**: train on public
   hives, test on Turkish phone audio. That cross-domain result is the novel part.

## Layout
```
config.yaml            params + label rules (the one file you edit)
src/
  config.py            config loader
  inspect_data.py      look at a download before parsing it
  build_manifest.py    audio folder -> manifest.csv
  audio.py             load / normalize / segment
  features.py          log-mel + MFCC
  dataset.py           manifest -> (X, y, groups)
  baseline.py          hive-aware CV + classical model
  metrics.py           macro-F1, confusion matrix
scripts/
  make_synthetic.py    fake data for the smoke test
  run_baseline.py      end-to-end entry point
```
