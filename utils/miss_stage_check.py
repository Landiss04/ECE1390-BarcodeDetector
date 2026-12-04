"""stage-by-stage check of the headline misses on the test photos

usage (from the project root):  python utils/miss_stage_check.py

for every test miss of the headline method (gxgy_shape) it prints
  - how much of the ground-truth barcode survives Otsu and the opening
  - the blob that covers most of the barcode: its fill (area / minAreaRect) and aspect
  - the blob that was chosen
  - the IoU with the padding variant (ignore_padding=True)
These are the numbers quoted in the failure analysis of the report.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

UTILS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UTILS_DIR))

from detector import BarcodeImage
from evaluate import GXGY, DATASET

ROOT = UTILS_DIR.parent


def blob_stats(mask, W, H):
    pts = cv2.findNonZero(mask.astype(np.uint8))
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    fill = mask.sum() / max(rw * rh, 1)
    aspect = max(rw, rh) / max(min(rw, rh), 1e-9)
    return 100 * mask.sum() / (W * H), fill, aspect


def main():
    test = json.load(open(ROOT / "split.json"))["test"]
    print(f"{'image':13s} {'iou':>5s} {'gt in otsu':>10s} {'gt in open':>10s} "
          f"| best blob: fill aspect | chosen: area% fill aspect | iou nopad")
    for name in test:
        img = BarcodeImage.from_name(name, DATASET)
        GXGY.detect(img, which="gxgy", select="shape")
        iou = img.compute_iou()
        if iou >= 0.5:
            continue
        H, W = img.gray.shape
        gt = img.gt_mask.astype(bool)
        in_otsu = (gt & img.binary.astype(bool)).sum() / gt.sum()
        in_open = (gt & img.opened.astype(bool)).sum() / gt.sum()

        n, labels, _, _ = cv2.connectedComponentsWithStats(img.opened.astype(np.uint8), connectivity=8)
        best, best_ov = None, 0
        for k in range(1, n):
            ov = (labels == k)[gt].sum()
            if ov > best_ov:
                best, best_ov = k, ov
        best_txt = "none"
        if best is not None:
            _, fill, asp = blob_stats(labels == best, W, H)
            best_txt = f"{fill:.2f} {asp:5.1f}"
        a, f, s = blob_stats(img.pred_mask, W, H)

        img2 = BarcodeImage.from_name(name, DATASET)
        GXGY.detect(img2, which="gxgy", select="shape", ignore_padding=True)
        print(f"{name:13s} {iou:5.2f} {in_otsu:10.2f} {in_open:10.2f} "
              f"| {best_txt:>16s} | {a:5.1f} {f:.2f} {s:5.1f} | {img2.compute_iou():.2f}")


if __name__ == "__main__":
    main()
