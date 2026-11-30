"""make the results figure (test split) from the output of evaluate.py

usage (from the project root):
    python utils/evaluate.py
    python utils/make_figure.py
"""
import sys
import csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# evaluate.py and detector.py live next to this file
from pathlib import Path
UTILS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UTILS_DIR))

from detector import BarcodeImage
from evaluate import METHODS, IOU_THRESH, DATASET, OUT_DIR

# nicer names for the bar chart
LABELS = {
    "baseline_dark": "baseline\n(dark = object)",
    "baseline_light": "baseline\n(light = object)",
    "gxgy": "Gx-Gy score",
    "tensor": "structure tensor\nscore",
    "gxgy_morph":      "Gx-Gy\n+ close/open",
    "tensor_morph":    "tensor\n+ close/open",
    "gxgy_open_only":   "Gx-Gy\nopen only",
    "tensor_open_only": "tensor\nopen only",
    "gxgy_shape":      "Gx-Gy\n+ shape select",
    "tensor_shape":    "tensor\n+ shape select",
}

# bars shown in the figure (ablations and the padding variant stay in the tables)
SHOWN = ["baseline_dark", "baseline_light", "gxgy", "tensor",
         "gxgy_morph", "tensor_morph", "gxgy_shape", "tensor_shape"]
EXAMPLES = "gxgy_shape"   # headline method, chosen on the tune split


def pick_examples(rows, method):
    """pick up to three images by a fixed rule, so the examples are not hand picked"""
    ious = np.array([r[method] for r in rows])
    picks = []

    # typical hit: the hit closest to the median iou of all hits
    hits = np.where(ious >= IOU_THRESH)[0]
    if len(hits):
        i = hits[np.argmin(np.abs(ious[hits] - np.median(ious[hits])))]
        picks.append(("typical hit", rows[i]["name"]))

    # near miss: the miss closest to iou 0.4, among misses that still overlap
    near = np.where((ious >= 0.1) & (ious < IOU_THRESH))[0]
    if len(near):
        i = near[np.argmin(np.abs(ious[near] - 0.4))]
        picks.append(("near miss", rows[i]["name"]))

    # wrong object: the middle one of all the misses with iou below 0.1
    wrong = np.where(ious < 0.1)[0]
    if len(wrong):
        picks.append(("wrong object", rows[wrong[len(wrong) // 2]]["name"]))
    return picks


def overlay(name, method):
    """image with the ground truth outline in green and our prediction in red"""
    img = BarcodeImage.from_name(name, DATASET)
    METHODS[method](img)
    out = img.image.copy()
    for mask, color in ((img.gt_mask, (0, 255, 0)), (img.pred_mask, (0, 0, 255))):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 3)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), img.iou


def main():
    # read the per image results and keep the test split only
    with open(OUT_DIR / "per_image_iou.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    for r in rows:
        for m in METHODS:
            r[m] = float(r[m])

    # detection rate and mean iou for the methods in the figure
    rates = [np.mean([r[m] >= IOU_THRESH for r in rows]) for m in SHOWN]
    means = [np.mean([r[m] for r in rows]) for m in SHOWN]

    fig = plt.figure(figsize=(11, 7.5))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])

    # top: grouped bars, one pair per method
    ax = fig.add_subplot(grid[0, :])
    x = np.arange(len(SHOWN))
    b1 = ax.bar(x - 0.2, rates, 0.4, color="#0072B2",
                label=f"detection rate (IoU >= {IOU_THRESH})")
    b2 = ax.bar(x + 0.2, means, 0.4, color="#E69F00", label="mean IoU")
    for bars, vals, pct in ((b1, rates, True), (b2, means, False)):
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                    f"{100 * v:.1f}%" if pct else f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in SHOWN], fontsize=8)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("detection rate / mean IoU")
    ax.set_title(f"Held-out test split (n = {len(rows)}), settings frozen on the tune split")
    ax.legend(loc="upper left")

    # bottom: example outputs of the headline method
    for col, (title, name) in enumerate(pick_examples(rows, EXAMPLES)):
        shown, iou = overlay(name, EXAMPLES)
        axi = fig.add_subplot(grid[1, col])
        axi.imshow(shown)
        axi.set_title(f"{title}\n{name}, IoU = {iou:.2f}", fontsize=9)
        axi.axis("off")
    fig.text(0.5, 0.005, "green = ground truth, red = our prediction (Gx-Gy + shape selection)",
             ha="center", fontsize=9)

    fig.tight_layout(rect=(0, 0.02, 1, 1))
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "results_figure_test.png"
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()
