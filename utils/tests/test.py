import sys
from pathlib import Path

# detector.py lives one folder up (utils/), so add it to the import path
UTILS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(UTILS_DIR))

from detector import BarcodeImage

PROJECT_ROOT = UTILS_DIR.parent
DATASET = PROJECT_ROOT / "barcodes" / "1d_barcode_extended_plain"

image_paths = sorted((DATASET / "Original").glob("*.png"))[:20]

for img_path in image_paths:
    image = BarcodeImage.from_name(img_path.stem, DATASET)

    print(image.name)
    print("image:", image.image.shape, image.image.dtype)
    print("gray: ", image.gray.shape)
    print("mask: ", image.gt_mask.shape, image.gt_mask.dtype, "pixels set:", image.gt_mask.sum())
    print("angle: ", image.gt_angle)

    image.pred_mask = image.gt_mask.copy()
    print(f"iou (pred = gt): {image.compute_iou()}")
    image.reset()
    print()

# synthetic check: draw a barcode with a known mask and make sure every method finds it
import numpy as np
from detector import BarcodeDetector

# light gray page with vertical black bars
canvas = np.full((480, 640), 200, np.uint8)
for i, x in enumerate(range(220, 420, 10)):
    canvas[180:300, x:x + 4 + 2 * (i % 2)] = 20
truth = np.zeros(canvas.shape, bool)
truth[180:300, 220:416] = True

# reuse one loaded image and swap in the synthetic pixels
fake = BarcodeImage.from_name(image_paths[0].stem, DATASET)
fake.gray, fake.gt_mask = canvas, truth

detector = BarcodeDetector()
for which in ("gxgy", "tensor"):
    for select in ("largest", "shape"):
        detector.detect(fake, which=which, select=select)
        print(f"synthetic {which:<6} {select:<7} iou = {fake.iou:.3f}")
        assert fake.iou >= 0.5, f"{which}/{select} missed the synthetic barcode"
print("synthetic check passed")
