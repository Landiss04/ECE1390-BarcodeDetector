"""write the result tables for the report from the saved per image results

usage (from the project root):
    python utils/evaluate.py --final
    python utils/summarize.py

reads results/per_image_iou.csv (tuned) and results/per_image_iou_untuned.csv
(the defaults before tuning), writes results/summary.md
"""
import sys
import csv
from pathlib import Path
import numpy as np

# evaluate.py lives next to this file
UTILS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UTILS_DIR))

from evaluate import METHODS, IOU_THRESH, OUT_DIR

HEADLINE = "gxgy_shape"
BASELINE = "baseline_light"   # the better of the two baselines on tune
TILT_EDGES = [0, 15, 45, 90]


def load(path):
    with open(path) as f:
        return [r for r in csv.DictReader(f) if r["split"] != "excluded"]


def ious(rows, method):
    return np.array([float(r[method]) for r in rows])


def cell(rows, method):
    """detection rate / mean iou as text"""
    if not rows:
        return "-"
    v = ious(rows, method)
    return f"{100 * np.mean(v >= IOU_THRESH):.1f}% / {v.mean():.3f}"


def wilson(hits, n, z=1.96):
    """95% confidence interval for a detection rate, in percent"""
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


def group(name):
    """the three file naming styles in the dataset"""
    return "IMAG" if name.startswith("IMAG") else "PICT" if name.startswith("PICT") else "numeric"


def main():
    rows = load(OUT_DIR / "per_image_iou.csv")
    before = load(OUT_DIR / "per_image_iou_untuned.csv")
    split = {s: [r for r in rows if r["split"] == s] for s in ("tune", "test")}
    old = {s: [r for r in before if r["split"] == s] for s in ("tune", "test")}
    test = split["test"]

    lines = ["# Results", "",
             "Each cell is detection rate (IoU >= 0.5) / mean IoU.",
             f"Headline method: `{HEADLINE}`. Baseline: `{BASELINE}`.",
             "`*_nopad` is a secondary result that ignores black padding.", "",
             "## All methods, frozen settings", ""]
    lines += table(["method", f"tune (n={len(split['tune'])})", f"test (n={len(test)})"],
                   [[m, cell(split["tune"], m), cell(test, m)] for m in METHODS])

    # interval for the main numbers
    lines += ["", "## 95% confidence intervals on test (Wilson)", ""]
    ci = []
    for m in (HEADLINE, "gxgy_shape_nopad", "tensor_shape", "tensor_shape_nopad"):
        hits = int(np.sum(ious(test, m) >= IOU_THRESH))
        lo, hi = wilson(hits, len(test))
        ci.append([m, f"{hits}/{len(test)}", f"{lo:.1f}% to {hi:.1f}%"])
    lines += table(["method", "hits", "interval"], ci)

    # gap between the splits before and after tuning
    lines += ["", "## Before and after tuning", ""]
    gap = []
    for m in (HEADLINE, "tensor_shape"):
        for label, data in (("defaults", old), ("tuned", split)):
            a = 100 * np.mean(ious(data["tune"], m) >= IOU_THRESH)
            b = 100 * np.mean(ious(data["test"], m) >= IOU_THRESH)
            gap.append([m, label, cell(data["tune"], m), cell(data["test"], m), f"{a - b:.1f} pts"])
    lines += table(["method", "settings", "tune", "test", "detection gap"], gap)

    # which test images changed between two versions
    lines += ["", "## Paired changes on test", ""]
    changes = []
    old_by_name = {r["name"]: r for r in old["test"]}
    for m in (HEADLINE, "tensor_shape"):
        for label, a, b in (
                (f"{m}: defaults -> tuned", [old_by_name[r["name"]] for r in test], m),
                (f"{m}: tuned -> nopad", test, m + "_nopad")):
            was = ious(a, m) >= IOU_THRESH
            now = ious(test, b) >= IOU_THRESH
            changes.append([label, int(np.sum(~was & now)), int(np.sum(was & ~now))])
    lines += table(["change", "misses fixed", "hits lost"], changes)

    # results by group, for the ethics and limitations section
    methods = [HEADLINE, "tensor_shape"]
    lines += ["", "## Test results by photo group", ""]
    out = []
    for g in ("numeric", "IMAG", "PICT"):
        sub = [r for r in test if group(r["name"]) == g]
        out.append([g, len(sub)] + [cell(sub, m) for m in methods])
    lines += table(["group", "n"] + methods, out)

    lines += ["", "## Test results by tilt", ""]
    out = []
    for lo, hi in zip(TILT_EDGES[:-1], TILT_EDGES[1:]):
        top = hi + 1 if hi == TILT_EDGES[-1] else hi
        sub = [r for r in test if lo <= float(r["gt_tilt"]) < top]
        out.append([f"{lo}-{hi} deg", len(sub)] + [cell(sub, m) for m in methods])
    lines += table(["tilt", "n"] + methods, out)

    # every headline miss on test, worst first
    misses = sorted((float(r[HEADLINE]), r["name"], float(r["gt_tilt"]))
                    for r in test if float(r[HEADLINE]) < IOU_THRESH)
    lines += ["", f"## Headline misses on test ({len(misses)})", ""]
    lines += table(["image", "IoU", "tilt (deg)"],
                   [[n, f"{i:.2f}", f"{t:.1f}"] for i, n, t in misses])

    text = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
