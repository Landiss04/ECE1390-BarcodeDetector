# 1D barcode localization (ECE 1390)

Repository: https://github.com/Landiss04/ECE1390-BarcodeDetector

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
ArTe-Lab `1d_barcode_extended_plain` (Zamberletti, Gallo, Albertini, ACPR 2013).
Dataset page: https://artelab.dista.uninsubria.it/downloads/datasets/barcode/hough_barcode_1d/hough_barcode_1d.html

Download "dataset no.2 plain" (`1d_barcode_extended_plain.zip`) and unzip it into
`barcodes/` at the repository root, so the photos end up in
`barcodes/1d_barcode_extended_plain/Original/` and the masks in
`barcodes/1d_barcode_extended_plain/Detection/`. A clone of this repository
already includes this folder, so the download is only needed for the code zip.

365 images; 6 are excluded because a second barcode is visible but unlabeled.
The other 359 are split into 100 tune and 259 test (`split.json`, seed 1390).

## Setup
Python 3.11 or newer, from the repository root:

    python -m venv .venv
    .venv\Scripts\activate        (Windows)
    source .venv/bin/activate     (macOS / Linux)
    pip install -r requirements.txt

## Reproduce the main result
From the repository root, after setup and data:

    python utils/evaluate.py --final

The headline method is `gxgy_shape`. Its line in the test table should read:

    gxgy_shape                     94.2%       0.838

That is 244 of 259 test photos detected (IoU >= 0.5), mean IoU 0.838. It takes
about a minute.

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
| `python utils/miss_stage_check.py` | stage-by-stage numbers for each headline test miss |

## Results
See `results/summary.md`. Tuning details are in `results/tuning_notes.md` and
`results/tuning_log.csv`; failure analysis notes are in `results/analysis_notes.md`.

## Follow-up (added after the official test run)
Rotate and retry (`utils/followup.py`) runs Gx-Gy at 0 degrees plus the 5 strongest
bar directions and keeps the blob with the most stripes. Its settings were chosen on
the tune images and rotated copies of them. See `results/followup_summary.md`.
The official result remains the one in `results/summary.md`.
