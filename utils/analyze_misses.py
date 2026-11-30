"""look at why the shape-selected methods miss

usage (from the project root):
    python utils/analyze_misses.py          (tune split, used during development)
    python utils/analyze_misses.py --test   (test split, only to describe the final run)

writes results/miss_analysis_<split>.csv and results/misses_<score>_<split>.png
"""
import sys
import csv
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# evaluate.py and detector.py live next to this file
UTILS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UTILS_DIR))

from detector import BarcodeImage
from evaluate import load_split, GXGY, TENSOR, IOU_THRESH, DATASET, OUT_DIR

DETECTORS = {"gxgy": GXGY, "tensor": TENSOR}


def categorize(recall, precision):
    """name the miss from how the predicted blob overlaps the ground truth"""
    if recall < 0.1:
        return "wrong object"
    if precision >= 0.8:
        return "partial cover"
    if recall >= 0.8:
        return "too large"
    return "shifted overlap"


def best_blob_iou(img):
    """highest iou any connected component reached, to separate the two causes"""
    best = 0.0
    for k in range(1, img.labels.max() + 1):
        blob = img.labels == k
        inter = np.logical_and(blob, img.gt_mask).sum()
        best = max(best, inter / np.logical_or(blob, img.gt_mask).sum())
    return float(best)


def describe(img, which):
    """measurements of one missed image"""
    pred, gt = img.pred_mask, img.gt_mask
    inter = np.logical_and(pred, gt).sum()
    recall = float(inter / gt.sum())
    precision = float(inter / max(pred.sum(), 1))

    # shape of the blob that was picked
    pts = cv2.findNonZero(pred.astype(np.uint8))
    (cx, cy), (w, h), _ = cv2.minAreaRect(pts)

    # distance between blob centre and barcode centre, in pixels
    gy, gx = np.nonzero(gt)
    dist = float(np.hypot(cx - gx.mean(), cy - gy.mean()))

    # dominant bar direction in the extra pixels (near 90 means horizontal edges)
    extra = pred & ~gt
    extra_tilt = BarcodeImage.gradient_tilt(img.gray, extra) if extra.sum() > 100 else np.nan

    # does the blob touch the image border
    x, y, bw, bh = cv2.boundingRect(pts)
    border = x <= 1 or y <= 1 or x + bw >= gt.shape[1] - 1 or y + bh >= gt.shape[0] - 1

    passed = [c for c in img.candidates if c["passed"]]
    return {"method": which, "name": img.name, "iou": round(img.iou, 3),
            "category": categorize(recall, precision),
            "recall": round(recall, 3), "precision": round(precision, 3),
            "n_candidates": len(img.candidates), "n_passed": len(passed),
            "blob_area_frac": round(float(pred.mean()), 4),
            "gt_area_frac": round(float(gt.mean()), 4),
            "rectangularity": round(float(pred.sum() / max(w * h, 1)), 3),
            "aspect": round(float(max(w, h) / max(min(w, h), 1)), 2),
            "centre_dist": round(dist, 1), "touches_border": border,
            "extra_tilt": round(float(extra_tilt), 1), "gt_tilt": round(img.gt_tilt, 1),
            "best_blob_iou": round(best_blob_iou(img), 3)}


def montage(misses, which, split):
    """green = ground truth, red = prediction, one panel per miss"""
    cols = min(4, max(2, len(misses)))
    rows = int(np.ceil(len(misses) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.3 * rows), squeeze=False,
                             layout="constrained")
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (info, shown) in zip(axes.ravel(), misses):
        ax.imshow(shown)
        ax.set_title(f"{info['name']}  IoU {info['iou']:.2f}\n{info['category']}", fontsize=9)
    fig.suptitle(f"{which} + shape selection, {split} misses (green = truth, red = ours)")
    fig.savefig(OUT_DIR / f"misses_{which}_{split}.png", dpi=150)
    plt.close(fig)


def outline(img):
    """draw both mask outlines on a copy of the photo"""
    out = img.image.copy()
    for mask, color in ((img.gt_mask, (0, 255, 0)), (img.pred_mask, (0, 0, 255))):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 3)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def upright_only_hit(img):
    """experiment: tensor score with horizontal-edge areas removed

    if the tensor misses because it accepts any direction, zeroing the places
    where vertical-edge energy dominates should recover them
    """
    d = TENSOR
    img.reset()
    d.compute_score(img)
    img.score = img.score * (img.jxx > img.jyy)
    d.segment(img, "tensor")
    d.morph(img)
    d.pick_shape(img, img.opened)
    return img.compute_iou()


def main():
    tune, test = load_split()
    split = "test" if "--test" in sys.argv else "tune"
    names = test if split == "test" else tune
    found = {w: [] for w in DETECTORS}
    normal, filtered, tilts = {}, {}, {}
    masked = {w: [] for w in DETECTORS}

    for name in sorted(names):
        img = BarcodeImage.from_name(name, DATASET)
        tilts[name] = img.gt_tilt
        for which, detector in DETECTORS.items():
            detector.detect(img, which=which, select="shape")
            if which == "tensor":
                normal[name] = img.iou
            if img.iou < IOU_THRESH:
                found[which].append((describe(img, which), outline(img)))
        filtered[name] = upright_only_hit(img)
        for which, detector in DETECTORS.items():
            detector.detect(img, which=which, select="shape", ignore_padding=True)
            masked[which].append(img.iou)

    # one row per miss
    OUT_DIR.mkdir(exist_ok=True)
    rows = [info for w in found for info, _ in found[w]]
    with open(OUT_DIR / f"miss_analysis_{split}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # counts per category and the montage
    for which, misses in found.items():
        infos = [i for i, _ in misses]
        print(f"\n{which}: {len(infos)} misses of {len(names)}")
        for c in sorted({i["category"] for i in infos}):
            print(f"  {c:<16}{sum(i['category'] == c for i in infos)}")
        print(f"  a blob with iou >= 0.5 existed but was not picked: "
              f"{sum(i['best_blob_iou'] >= IOU_THRESH for i in infos)}")
        for i in infos:
            print("  ", {k: v for k, v in i.items() if k != "method"})
        if misses:
            montage(misses, which, split)

    # direction experiment on the whole tune split
    print("\ntensor vs tensor with horizontal-edge areas removed")
    for label, ious in (("tensor", normal), ("filtered", filtered)):
        v = np.array(list(ious.values()))
        print(f"  {label:<9} hits {np.sum(v >= IOU_THRESH)}/{len(v)}  mean iou {v.mean():.3f}")
    fixed = [n for n in normal if normal[n] < IOU_THRESH <= filtered[n]]
    broke = [n for n in normal if filtered[n] < IOU_THRESH <= normal[n]]
    print("  fixed:", [(n, round(tilts[n], 1)) for n in fixed])
    print("  broke:", [(n, round(tilts[n], 1)) for n in broke])

    # padding experiment on the whole tune split
    print()
    print("scores zeroed near black padding (secondary variant)")
    for which, ious in masked.items():
        v = np.array(ious)
        print(f"  {which:<9} hits {np.sum(v >= IOU_THRESH)}/{len(v)}  mean iou {v.mean():.3f}")


if __name__ == "__main__":
    main()
