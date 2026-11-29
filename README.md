# 1D barcode localization (ECE 1390)

Team: Felipe Correa, Christian Jantio, Landis Strohecker

Input: a photo. Output: a binary mask of the barcode. A prediction is a hit when
its IoU with the ground truth mask is at least 0.5.

## Pipeline
1. Gaussian blur, then Sobel gradients
2. Score map: Gx - Gy (headline) or structure tensor coherence x energy
3. Otsu threshold
4. Morphological closing, then opening
5. Connected components, then pick the blob by area, rectangularity and aspect ratio

## Data
ArTe-Lab `1d_barcode_extended_plain` (Zamberletti, Gallo, Albertini, ACPR 2013),
in `barcodes/`. 365 images; 6 are excluded because a second barcode is visible but
unlabeled. The other 359 are split into 100 tune and 259 test (`split.json`, seed 1390).

## Setup
Python 3.10 or newer, from the repository root:

    python -m venv .venv
    .venv\Scripts\activate        (Windows)
    source .venv/bin/activate     (macOS / Linux)
    pip install numpy opencv-python==4.10.0.84 "matplotlib>=3.9"

`requirements.txt` pins `numpy==2.3.5`, which needs Python 3.11 or newer.

## Run
Run everything from the repository root.

| command | what it does |
|---|---|
| `python utils/tests/test.py` | quick sanity checks |
| `python utils/evaluate.py` | all methods, prints the tune table |
| `python utils/evaluate.py --final` | also prints the test table (frozen settings only) |
| `python utils/summarize.py` | result tables in `results/summary.md` |
| `python utils/make_figure.py` | main results figure |
| `python utils/angle_figure.py` | detection rate by tilt |
| `python utils/analyze_misses.py [--test]` | failure categories and montages |
| `python utils/stage_figure.py NAME` | every pipeline stage for one image |
| `python utils/tune.py` | redo the parameter search (tune split only) |
| `python utils/make_split.py out.json` | regenerate the split to compare |
| `python utils/check_duplicates.py` | same products across tune and test |
| `python utils/followup.py [--final, --figure]` | follow-up: rotate and retry, coherence score |

## Results
See `results/summary.md`. Tuning details are in `results/tuning_notes.md` and
`results/tuning_log.csv`; failure analysis notes are in `results/analysis_notes.md`.

## Follow-up (added after the official test run)
Rotate and retry (`utils/followup.py`) runs Gx-Gy at 0 degrees plus the 5 strongest
bar directions and keeps the blob with the most stripes. Its settings were chosen on
the tune images and rotated copies of them. See `results/followup_summary.md`.
The official result remains the one in `results/summary.md`.
