import numpy as np
import cv2
from pathlib import Path

class BarcodeImage:
    """ Structure used to handle the individual image data

    Attributes:

    """
    def __init__(self, image_path, mask_path=None):
        self.image_path = image_path
        self.mask_path = mask_path
        self.name = Path(image_path).stem

        #inputs
        self.image = cv2.imread(str(image_path))
        if self.image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)

        # ground truth (not cleared by reset)
        self.gt_mask = None
        self.gt_angle = None
        self.gt_tilt = None
        if mask_path is not None:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f"Could not read mask: {mask_path}")
            if mask.shape != self.gray.shape:
                raise ValueError(f"{self.name}: mask shape: {mask.shape} != image shape {self.gray.shape})")
            self.gt_mask = mask > 0
            self.compute_gt_angle()

        #pipeline values, values should be assigned via BarcodeDetector
        self.blurred = None
        self.gx = None
        self.gy = None

        self.jxx = None
        self.jyy = None
        self.jxy = None
        self.coherence = None
        self.energy = None
        self.score_gxgy = None
        self.score = None

        self.otsu_thresh = None
        self.binary = None
        self.closed = None
        self.opened = None

        self.labels = None
        self.stats = None
        self.candidates = None
        self.pred_rect = None
        self.pred_angle = None
        self.pred_mask = None

        self.iou = None

    @classmethod
    def from_name(cls, name, root):
        """Build a barcode image from a file stem I.E. "04102009081"

        """
        root = Path(root)
        image_path = root / "Original" / f"{name}.png"
        mask_path = root / "Detection" / f"{name}.png"

        return cls(image_path, mask_path)

    def compute_gt_angle(self):
        """Set gt_angle on gt_mask's nonzero pixles

        """
        if self.gt_mask is None:
            raise ValueError("Gt mask is None")

        pts = cv2.findNonZero(self.gt_mask.astype(np.uint8))
        if pts is None:
            raise ValueError(f"{self.name}: gt mask is empty")

        self.gt_angle = cv2.minAreaRect(pts)[2]
        self.gt_tilt = self.gradient_tilt(self.gray, self.gt_mask)
        return self.gt_angle

    @staticmethod
    def gradient_tilt(gray, mask):
        """tilt of the bars away from vertical inside mask, in degrees from 0 to 90

        uses the dominant gradient direction (structure tensor summed over the
        mask). gradients point across the bars, so vertical bars give horizontal
        gradients and tilt 0. this does not depend on the mask's shape, unlike
        minAreaRect, whose long side can run along or across the bars
        """
        f = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)[mask]
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)[mask]

        # dominant gradient direction, in degrees from horizontal
        theta = 0.5 * np.degrees(np.arctan2(2 * np.sum(gx * gy),
                                            np.sum(gx * gx) - np.sum(gy * gy)))
        # fold so it does not matter which way the gradient points
        a = theta % 180
        return float(min(a, 180 - a))

    def compute_iou(self):
        """setting iou, via gt and pred masks

        """
        if self.gt_mask is None or self.pred_mask is None:
            raise ValueError("gt mask and/or predicted mask is None")

        intersection = np.logical_and(self.gt_mask, self.pred_mask)
        union = np.logical_or(self.gt_mask, self.pred_mask)

        union_sum = np.sum(union)
        self.iou = float(np.sum(intersection) / union_sum) if union_sum > 0 else 0.0
        return self.iou

    def reset(self):
        """Reset all of the intermediate values

        """
        self.blurred = None
        self.gx = None
        self.gy = None

        self.jxx = None
        self.jyy = None
        self.jxy = None
        self.coherence = None
        self.energy = None
        self.score_gxgy = None
        self.score = None

        self.otsu_thresh = None
        self.binary = None
        self.closed = None
        self.opened = None

        self.labels = None
        self.stats = None
        self.candidates = None
        self.pred_rect = None
        self.pred_angle = None
        self.pred_mask = None

        self.iou = None

    def __repr__(self):
        h, w = self.gray.shape
        return (f"BarcodeImage(name={self.name!r}, size={w}x{h}, "
                f"has_mask={self.gt_mask is not None}, iou={self.iou})")



# frozen settings from utils/tune.py (tune split only, see results/tuning_notes.md)
# each score was tuned separately, so each keeps its own values
TUNED = {
    "gxgy":   {"blur_ksize": 5, "sobel_ksize": 3, "window": 31,
               "close_ksize": (21, 21), "open_ksize": (7, 7),
               "min_area_frac": 0.01, "min_rect": 0.5, "aspect_range": (1.0, 6.0)},
    "tensor": {"blur_ksize": 5, "sobel_ksize": 3, "window": 27,
               "close_ksize": (31, 11), "open_ksize": (7, 7),
               "min_area_frac": 0.01, "min_rect": 0.5, "aspect_range": (1.0, 6.0)},
}


class BarcodeDetector:
    """ Detects the barcodes from the images, applys different image processing methods.

    Attributes:  blur_ksize:  odd Gaussian kernel size applied before gradients
        sobel_ksize: Sobel kernel size
        window:      side length of the box window used to integrate gradient
                     statistics (should be roughly the size of a few bars)
    """
    # the defaults are the tuned values of the headline method, gxgy
    def __init__(self, blur_ksize=5, sobel_ksize=3, window=31, close_ksize=(21,21), open_ksize=(7,7),
                 min_area_frac=0.01, min_rect=0.5, aspect_range=(1.0, 6.0)):
        self.blur_ksize = blur_ksize    # how much to smooth the image first (must be odd)
        self.sobel_ksize = sobel_ksize  # size of the edge-detecting filter
        self.window = window            # size of the neighborhood we look at around each pixel
        self.close_ksize = close_ksize # (w,h) of the closing element
        self.open_ksize = open_ksize # (w,h) of the opening element

        #shape based blob selection
        self.min_area_frac = min_area_frac #smallest blob that was kept (as a fraction of the area)
        self.min_rect = min_rect #blob area / minarearect must be at least this to be valid
        self.aspect_range = aspect_range #(low, high) allowed for long side / short side

    def compute_score(self, img):
        """fill img with both score maps (gxgy and tensor), each scaled to 0..1"""
        k = self.blur_ksize
        w = (self.window, self.window)  # neighborhood as a (width, height) tuple
        eps = 1e-6                      # tiny number to avoid dividing by zero later

        img.blurred = cv2.GaussianBlur(img.gray, (k, k), 0) # Blur the grayscale image slightly so camera noise doesn't create fake edges
        # Convert to float so the edge math can go negative
        f = img.blurred.astype(np.float32)

        img.gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=self.sobel_ksize) #how fast brightness changes left-to-right (big at vertical bars)
        img.gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=self.sobel_ksize) #how fast brightness changes top-to-bottom (small at vertical bars)

        # Score 1: the simple version from our proposal 
        ax = cv2.boxFilter(np.abs(img.gx), -1, w)# Average the horizontal edge strength over each neighborhood
        ay = cv2.boxFilter(np.abs(img.gy), -1, w)# Average the vertical edge strength over each neighborhood
        # Barcode = strong horizontal change minus vertical change; negatives become 0
        img.score_gxgy = self._normalize(np.clip(ax - ay, 0, None))

        # Score 2: the tilt-proof version (structure tensor)
       
        img.jxx = cv2.boxFilter(img.gx * img.gx, -1, w) # Average gx*gx over each neighborhood: total horizontal edge energy
        img.jyy = cv2.boxFilter(img.gy * img.gy, -1, w)  # Average gy*gy: total vertical edge energy
        img.jxy = cv2.boxFilter(img.gx * img.gy, -1, w)# Average gx*gy: whether the edges lean diagonally (this is what captures tilt)

        # Energy = how strong the edges are overall in the neighborhood
        img.energy = img.jxx + img.jyy
        # Coherence = how much the edges agree on one direction
        # (near 1 = all parallel like barcode bars, near 0 = pointing everywhere)
        img.coherence = np.sqrt((img.jxx - img.jyy) ** 2 + 4 * img.jxy ** 2) \
                        / (img.energy + eps)

        # Multiply so a pixel needs both strong edges and a consistent direction.
        # (Coherence alone would light up on flat, noisy areas.)
        img.score = self._normalize(img.coherence * img.energy)
        return img.score

    @staticmethod
    def _normalize(m):
        m = m.astype(np.float32)
        lo, hi = float(m.min()), float(m.max())  # darkest and brightest values in the map
        # Stretch so the min becomes 0 and the max becomes 1; all zeros if the map is flat
        return (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m)

    def drop_padding(self, img):
        """secondary variant: zero both score maps next to solid black padding

        some photos have black bars on their edges, and the sharp boundary there
        can outscore the barcode. photos without padding are left unchanged
        """
        # bounding box of everything that is not pure black
        H, W = img.gray.shape
        x, y, w, h = cv2.boundingRect(cv2.findNonZero((img.gray > 0).astype(np.uint8)))

        # only sides with more than a few black pixels count as padded
        left, top, right, bottom = x > 4, y > 4, W - (x + w) > 4, H - (y + h) > 4
        if not (left or top or right or bottom):
            return

        # step half a window in from each padded side
        m = self.window // 2 + 3
        x0, y0 = (x + m if left else 0), (y + m if top else 0)
        x1, y1 = (x + w - m if right else W), (y + h - m if bottom else H)
        keep = np.zeros((H, W), np.float32)
        keep[y0:y1, x0:x1] = 1

        # zero outside the kept area and rescale to 0..1
        img.score = self._normalize(img.score * keep)
        img.score_gxgy = self._normalize(img.score_gxgy * keep)

    def segment(self, img, which="tensor"):
        """turn a score map into a binary image with otsu

        which: "tensor" uses the structure tensor score, "gxgy" uses the simple score
        """
        # pick which score map to threshold
        score_map = img.score if which == "tensor" else img.score_gxgy

        # otsu needs an 8-bit image, so stretch the 0..1 scores up to 0..255
        score8 = (score_map * 255).astype(np.uint8)

        # otsu picks the threshold from the histogram, nothing to tune
        img.otsu_thresh, img.binary = cv2.threshold(
            score8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return img.binary

    def morph(self, img, use_close=True, use_open=True):
        """closing merges fragments into one blob, opening removes the small specks

        a skipped step passes its input straight through, so even with no closing
        and no opening img.opened is still filled in
        """

        if use_close:
            k = cv2.getStructuringElement(cv2.MORPH_RECT, self.close_ksize)
            img.closed = cv2.morphologyEx(img.binary, cv2.MORPH_CLOSE, k)
        else:
            img.closed = img.binary

        if use_open:
            k = cv2.getStructuringElement(cv2.MORPH_RECT, self.open_ksize)
            img.opened = cv2.morphologyEx(img.closed, cv2.MORPH_OPEN, k)
        else:
            img.opened = img.closed

        return img.opened

    def pick_largest(self, img, src):
        """keep only the biggest white blob in src as the predicted mask"""
        # label every connected white blob (label 0 is the background)
        n, img.labels, img.stats, _ = cv2.connectedComponentsWithStats(
            src, connectivity=8)

        # start with an empty prediction
        img.pred_mask = np.zeros(img.gray.shape, dtype=bool)

        # nothing white at all, so the prediction stays empty
        if n <= 1:
            return img.pred_mask

        # skip the background and take the blob with the largest area
        areas = img.stats[1:, cv2.CC_STAT_AREA]
        best = 1 + int(np.argmax(areas))
        img.pred_mask = img.labels == best
        return img.pred_mask

    def pick_shape(self, img, src):
        """keep the blob that looks most like a barcode

        a blob passes if it is big enough, fills most of its minAreaRect
        (rectangularity) and has a barcode-like aspect ratio. among the blobs that
        pass, the one with the highest area * rectangularity wins. if none pass,
        the largest blob wins
        """

        #label every conn. blob
        n, img.labels, img.stats, _ = cv2.connectedComponentsWithStats(src, connectivity=8)
        img.pred_mask = np.zeros(img.gray.shape, dtype=bool)
        img.candidates = []

        if n <= 1:
            return img.pred_mask #nothing is white, prediction is empty

        min_area = self.min_area_frac * img.gray.size
        lo, hi = self.aspect_range

        for k in range(1, n):
            area = int(img.stats[k, cv2.CC_STAT_AREA])

            #skipping tiny blobs
            if area < min_area:
                continue

            pts = cv2.findNonZero((img.labels == k).astype(np.uint8))
            rect = cv2.minAreaRect(pts)
            w,h = rect[1]
            if min(w,h) == 0:
                continue #one pixel wide cannot have a shape

            rectangularity = area / (w * h)
            aspect = max(w,h) / min(w,h)
            passed = rectangularity >= self.min_rect and lo <= aspect <= hi

            img.candidates.append({"label": k, "area": area, "rect": rect,
                                   "rectangularity": rectangularity, "aspect": aspect, "passed":passed})

        passing = [c for c in img.candidates if c["passed"]]
        if passing:
            best = max(passing, key=lambda c: c["area"] * c["rectangularity"])
            label, img.pred_rect = best["label"], best["rect"]
        else:
            #none pass, pick the largest blob
            label = 1 + int(np.argmax(img.stats[1:, cv2.CC_STAT_AREA]))
            pts = cv2.findNonZero((img.labels == label).astype(np.uint8))
            img.pred_rect = cv2.minAreaRect(pts)

        img.pred_angle = img.pred_rect[2]
        img.pred_mask = img.labels == label
        return img.pred_mask

    def detect(self, img, which="tensor", use_close=True, use_open=True, select="largest",
               ignore_padding=False):
        """pipeline: score -> otsu -> close -> open -> blob selection -> iou

        select: "largest" keeps the biggest blob, "shape" uses the rectangularity
        and aspect ratio rules in pick_shape
        ignore_padding: also run drop_padding on the score maps
        """
        # clear anything left over from a previous run
        img.reset()

        # score every pixel, threshold it, keep the biggest blob
        self.compute_score(img)
        if ignore_padding:
            self.drop_padding(img)
        self.segment(img, which)
        self.morph(img, use_close, use_open)
        if select == "shape":
            self.pick_shape(img, img.opened)
        else:
            self.pick_largest(img, img.opened)

        # compare against the ground truth mask
        img.compute_iou()
        return img.pred_mask

    def baseline(self, img, dark_is_object=True):
        """baseline: otsu on the plain gray image, keep the largest blob

        dark_is_object: True treats the dark side of the otsu split as the object
        """
        # clear anything left over from a previous run
        img.reset()

        # otsu on the plain gray image, no blur and no gradients
        flag = cv2.THRESH_BINARY_INV if dark_is_object else cv2.THRESH_BINARY
        img.otsu_thresh, img.binary = cv2.threshold(
            img.gray, 0, 255, flag + cv2.THRESH_OTSU)

        # keep the biggest blob and score it
        self.pick_largest(img, img.binary)
        img.compute_iou()
        return img.pred_mask
