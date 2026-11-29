"""data check: do the same products appear in both tune and test?

decodes the number inside each labeled region with opencv's barcode reader.
only images and ground truth are used, no detector results

usage (from the project root):  python utils/check_duplicates.py
"""
import sys
from pathlib import Path
import cv2

# evaluate.py and detector.py live next to this file
UTILS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UTILS_DIR))

from detector import BarcodeImage
from evaluate import load_split, DATASET

MARGIN = 30   # pixels kept around the labeled region so the reader sees a quiet zone


def decode(img, reader):
    """return the barcode number in the labeled region, or None"""
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(img.gt_mask.astype("uint8")))
    crop = img.gray[max(y - MARGIN, 0):y + h + MARGIN, max(x - MARGIN, 0):x + w + MARGIN]

    # try the crop as is, then enlarged
    for scale in (1, 2):
        big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        text = reader.detectAndDecode(big)[0]
        if text:
            return text
    return None


def main():
    reader = cv2.barcode.BarcodeDetector()
    tune, test = load_split()

    codes = {}
    for name in sorted(tune | test):
        code = decode(BarcodeImage.from_name(name, DATASET), reader)
        if code:
            codes[name] = code

    tune_codes = {codes[n] for n in tune if n in codes}
    read_test = [n for n in test if n in codes]
    shared = [n for n in read_test if codes[n] in tune_codes]
    print(f"decoded {len(codes)} of {len(tune | test)} images")
    print(f"distinct numbers: {len(set(codes.values()))}")
    print(f"decoded test images whose number also appears in tune: {len(shared)} of {len(read_test)}")


if __name__ == "__main__":
    main()
