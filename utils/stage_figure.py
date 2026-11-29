"""show every pipeline stage for chosen images (headline method)

usage (from the project root):  python utils/stage_figure.py NAME [NAME ...]

writes results/stages_<NAME>.png
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# evaluate.py and detector.py live next to this file
UTILS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UTILS_DIR))

from detector import BarcodeImage
from evaluate import GXGY, DATASET, OUT_DIR
from make_figure import overlay


def main():
    for name in sys.argv[1:]:
        img = BarcodeImage.from_name(name, DATASET)
        GXGY.detect(img, which="gxgy", select="shape")
        result, iou = overlay(name, "gxgy_shape")

        # one panel per stage, in pipeline order
        panels = [(img.gray, "1. gray"), (img.score_gxgy, "2. Gx-Gy score"),
                  (img.binary, "3. Otsu"), (img.closed, "4. closing"),
                  (img.opened, "5. opening"), (result, f"6. selected blob, IoU {iou:.2f}")]

        fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), layout="constrained")
        for ax, (shown, title) in zip(axes.ravel(), panels):
            ax.imshow(shown, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"{name} (green = truth, red = ours)")

        out = OUT_DIR / f"stages_{name}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
