"""run every method on every image and report detection rate and mean iou

usage (from the project root):
    python utils/evaluate.py           (prints the tune table only)
    python utils/evaluate.py --final   (also prints the test table, frozen settings only)
"""
import sys
import csv
from pathlib import Path
import numpy as np
import json

# detector.py lives next to this file, so add this folder to the import path
UTILS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UTILS_DIR))

from detector import BarcodeImage, BarcodeDetector, TUNED

PROJECT_ROOT = UTILS_DIR.parent
DATASET = PROJECT_ROOT / "barcodes" / "1d_barcode_extended_plain"
OUT_DIR = PROJECT_ROOT / "results"

# a prediction counts as a hit when iou is at least this
IOU_THRESH = 0.5

# excluded: images where another 1d barcode is visible but unlabeled.
# found by visual inspection, list fixed before running any method,
# confirmed by the team
EXCLUDE = {"IMAG0494", "IMAG0495", "IMAG0496", "IMAG0499", "PICT0027a", "PICT0028"}

# one detector per score, each with its own frozen settings
GXGY = BarcodeDetector(**TUNED["gxgy"])
TENSOR = BarcodeDetector(**TUNED["tensor"])

# every method takes an image and leaves the iou on the image
METHODS = {
    "baseline_dark": lambda i: GXGY.baseline(i, dark_is_object=True),
    "baseline_light": lambda i: GXGY.baseline(i, dark_is_object=False),

    "gxgy": lambda i: GXGY.detect(i, which="gxgy", use_close=False, use_open=False),
    "tensor": lambda i: TENSOR.detect(i, which="tensor", use_close=False, use_open=False),

    # full pipeline, closing + opening
    "gxgy_morph": lambda i: GXGY.detect(i, which="gxgy"),
    "tensor_morph": lambda i: TENSOR.detect(i, which="tensor"),

    # opening only, no closing
    "gxgy_open_only": lambda i: GXGY.detect(i, which="gxgy", use_close=False),
    "tensor_open_only": lambda i: TENSOR.detect(i, which="tensor", use_close=False),

    # full pipeline, closing + opening + shape based blob selection
    "gxgy_shape": lambda i: GXGY.detect(i, which="gxgy", select="shape"),
    "tensor_shape": lambda i: TENSOR.detect(i, which="tensor", select="shape"),

    # secondary result, not the headline: same as *_shape but ignoring black padding
    "gxgy_shape_nopad": lambda i: GXGY.detect(i, which="gxgy", select="shape",
                                              ignore_padding=True),
    "tensor_shape_nopad": lambda i: TENSOR.detect(i, which="tensor", select="shape",
                                                  ignore_padding=True),
}

def load_split():
    """read the fixed tune/test split made by make_split.py"""
    with open(PROJECT_ROOT / "split.json") as f:
        split = json.load(f)
    return set(split["tune"]), set(split["test"])

def summarize(rows, names):
    """print detection rate and mean iou for each method over the given image names"""
    keep = [r for r in rows if r["name"] in names]
    print(f"{'method':<20}{'detection rate':>16}{'mean iou':>12}")
    for m in METHODS:
        ious = np.array([r[m] for r in keep])
        rate = 100 * np.mean(ious >= IOU_THRESH)
        print(f"{m:<20}{rate:>15.1f}%{ious.mean():>12.3f}")


def main():
    # list every image name in the dataset
    names = sorted(p.stem for p in (DATASET / "Original").glob("*.png"))

    tune,test = load_split()
    # run every method on every image and keep the iou
    rows = []
    for name in names:
        img = BarcodeImage.from_name(name, DATASET)
        row = {"name": name, "gt_angle": img.gt_angle, "gt_tilt": img.gt_tilt,
               "split": "tune" if name in tune else "test" if name in test else "excluded"}
        for m, run in METHODS.items():
            run(img)
            row[m] = img.iou
        rows.append(row)

    # save the per image results so the figure script can reuse them
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "per_image_iou.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "gt_angle", "gt_tilt", "split", *METHODS])
        writer.writeheader()
        writer.writerows(rows)

    # the test table stays hidden unless --final, so nothing gets chosen from it
    print(f"\ntune split (n={len(tune)})")
    summarize(rows, tune)
    if "--final" in sys.argv:
        print(f"\ntest split (n={len(test)})")
        summarize(rows, test)


if __name__ == "__main__":
    main()
