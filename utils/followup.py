"""follow-up methods, added AFTER the official test results had been seen

1. coherence score: use coherence as a real 0..1 ratio instead of multiplying it
   by the energy (that product cancels the ratio and leaves lambda1 - lambda2)
2. rotate and retry: run gx - gy at a few likely bar angles and keep the best blob

the official pipeline in detector.py is not changed.

usage (from the project root):
    python utils/followup.py           (development set only)
    python utils/followup.py --final   (one test run of the chosen variants)
    python utils/followup.py --figure  (chart from the saved test results)

development set: the tune images plus copies rotated by 30, 60 and 90 degrees
"""
import sys
import csv
from pathlib import Path
import numpy as np
import cv2

# detector.py and evaluate.py live next to this file
UTILS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UTILS_DIR))

from detector import BarcodeImage, BarcodeDetector, TUNED
from evaluate import load_split, IOU_THRESH, DATASET, OUT_DIR

ROTATIONS = [0, 30, 60, 90]   # degrees added to each tune image

# chosen on the development set only (results/followup_dev_log.csv)
CHOSEN_COHERENCE = {"how": "gate95", "rule": "shape", "window": 27, "close": 11}
CHOSEN_ROTATE = {"k": 5, "rule": "stripes"}


# ---------------------------------------------------------------- development set
def rotated_copy(img, angle):
    """rotate photo and mask together on a larger canvas

    valid marks the pixels that came from the photo, so the artificial black
    corners can be kept out of the scores
    """
    h, w = img.gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    M[0, 2] += (W - w) / 2
    M[1, 2] += (H - h) / 2

    gray = cv2.warpAffine(img.gray, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(img.gt_mask.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
    valid = cv2.warpAffine(np.ones((h, w), np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
    # step in from the corners so their edges do not count
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8), borderValue=0)
    return gray, mask > 0, valid.astype(bool)


def make_sample(img, angle):
    """(image object, valid mask or None, rotation) for one development image"""
    if angle == 0:
        return img, None, 0
    out = BarcodeImage(img.image_path)
    out.gray, out.gt_mask, valid = rotated_copy(img, angle)
    return out, valid, angle


# ---------------------------------------------------------------- stripe counting
def stripe_count(gray, blob, angle):
    """median number of dark/light changes across a blob, crossing bars at angle

    a barcode has dozens of changes on every line, a box edge has one or two
    """
    x, y, w, h = cv2.boundingRect(blob.astype(np.uint8))
    crop = gray[y:y + h, x:x + w]
    part = blob[y:y + h, x:x + w].astype(np.uint8)

    # turn the crop so the bars stand upright
    side = int(np.ceil(np.hypot(w, h)))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[0, 2] += (side - w) / 2
    M[1, 2] += (side - h) / 2
    turned = cv2.warpAffine(crop, M, (side, side), flags=cv2.INTER_LINEAR)
    inside = cv2.warpAffine(part, M, (side, side), flags=cv2.INTER_NEAREST) > 0
    if inside.sum() < 50:
        return 0.0

    # dark or light compared with the local average
    binary = cv2.adaptiveThreshold(turned, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY, 15, 5)

    # count changes along each row, using neighbours that are both in the blob
    changes = (binary[:, 1:] != binary[:, :-1]) & inside[:, 1:] & inside[:, :-1]
    rows = inside.sum(axis=1) >= 0.5 * inside.sum(axis=1).max()
    return float(np.median(changes[rows].sum(axis=1)))


def bar_angle(gx, gy, mask):
    """dominant gradient direction inside mask, in degrees from -90 to 90"""
    a, b = gx[mask], gy[mask]
    return 0.5 * np.degrees(np.arctan2(2 * np.sum(a * b), np.sum(a * a) - np.sum(b * b)))


# ---------------------------------------------------------------- 1. coherence score
def coherence_score(img, how):
    """score map built from the structure tensor in img (compute_score first)

    product: the official one, coherence * energy
    sqrt:    coherence * sqrt(energy), strong edges count less
    gateNN:  coherence, scaled down where energy is under its NN-th percentile
    """
    if how == "product":
        return img.score
    if how == "sqrt":
        return BarcodeDetector._normalize(img.coherence * np.sqrt(img.energy))

    level = np.percentile(img.energy, int(how[4:]))
    gate = np.clip(img.energy / (level + 1e-6), 0, 1)
    return BarcodeDetector._normalize(img.coherence * gate)


def finish(detector, img, score, valid):
    """otsu, morphology and shape selection on a given score map"""
    if valid is not None:
        score = score * valid
    img.score = score
    detector.segment(img, "tensor")
    detector.morph(img)
    detector.pick_shape(img, img.opened)


def prefer_stripes(img):
    """swap the selected blob for the passing candidate with the most stripes"""
    passing = [c for c in img.candidates if c["passed"]] or img.candidates
    if len(passing) < 2:
        return
    counts = []
    for c in passing:
        blob = img.labels == c["label"]
        counts.append(stripe_count(img.gray, blob, bar_angle(img.gx, img.gy, blob)))
    img.pred_mask = img.labels == passing[int(np.argmax(counts))]["label"]


def run_coherence(img, valid, params, how, rule):
    """one image with the coherence family of scores, returns the iou"""
    detector = BarcodeDetector(**params)
    img.reset()
    detector.compute_score(img)
    finish(detector, img, coherence_score(img, how), valid)
    if rule == "stripes":
        prefer_stripes(img)
    return img.compute_iou()


# ---------------------------------------------------------------- 2. rotate and retry
def candidate_angles(gx, gy, valid, k):
    """0 degrees plus the k strongest peaks of the gradient direction histogram"""
    mag = np.hypot(gx, gy)
    if valid is not None:
        mag = mag * valid

    # only clear edges vote, with their strength as the weight
    strong = mag > np.percentile(mag, 85)
    theta = np.degrees(np.arctan2(gy[strong], gx[strong])) % 180
    hist = np.bincount((theta // 5).astype(int) % 36, weights=mag[strong], minlength=36)

    # circular smoothing, then take peaks at least 15 degrees apart
    smooth = hist + np.roll(hist, 1) + np.roll(hist, -1)
    angles = [0.0]
    for b in np.argsort(smooth)[::-1]:
        a = b * 5 + 2.5
        if all(min(abs(a - o) % 180, 180 - abs(a - o) % 180) >= 15 for o in angles):
            angles.append(float(a))
        if len(angles) == k + 1:
            break
    return angles


def run_rotate(img, valid, params, k, rule):
    """gx - gy measured along several angles, keep the best blob, returns the iou

    projecting the gradient onto an angle gives the same gx - gy as rotating the
    photo by that angle, without interpolation or new black corners

    rule picks between angles without using the ground truth:
    evidence: largest total raw score inside the blob
    stripes:  most dark/light changes, weighted by rectangularity
    """
    detector = BarcodeDetector(**params)
    w = (detector.window, detector.window)
    img.reset()
    detector.compute_score(img)
    gx, gy = img.gx, img.gy

    best_value, best_mask = -1.0, None
    for angle in candidate_angles(gx, gy, valid, k):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        along = cv2.boxFilter(np.abs(c * gx + s * gy), -1, w)
        across = cv2.boxFilter(np.abs(c * gy - s * gx), -1, w)
        raw = np.clip(along - across, 0, None)

        finish(detector, img, BarcodeDetector._normalize(raw), valid)
        blob = img.pred_mask
        if not blob.any():
            continue

        # rectangularity of the selected blob
        pts = cv2.findNonZero(blob.astype(np.uint8))
        rw, rh = cv2.minAreaRect(pts)[1]
        rect = min(blob.sum() / max(rw * rh, 1), 1.0)

        if rule == "evidence":
            value = float(raw[blob].sum()) * rect
        else:
            value = stripe_count(img.gray, blob, angle) * rect
        if value > best_value:
            best_value, best_mask = value, blob

    if best_mask is not None:
        img.pred_mask = best_mask
    return img.compute_iou()


# ---------------------------------------------------------------- development runs
def evaluate_dev(samples, run):
    """hits and mean iou on the original images, the rotated copies, and all"""
    ious = np.array([run(img, valid) for img, valid, _ in samples])
    rot = np.array([angle for _, _, angle in samples])
    out = {}
    for label, keep in (("orig", rot == 0), ("rotated", rot != 0), ("all", rot >= 0)):
        out[label] = (int(np.sum(ious[keep] >= IOU_THRESH)), float(ious[keep].mean()))
    return out


def report(log, stage, name, result):
    row = {"stage": stage, "variant": name}
    for label, (hits, miou) in result.items():
        row[f"{label}_hits"], row[f"{label}_iou"] = hits, round(miou, 4)
    log.append(row)
    print(f"  {name:<44}" + "".join(f"{label} {h:>3} / {m:.3f}   " for label, (h, m) in result.items()))


def best_of(results):
    """fixed rule: most hits over the whole development set, then mean iou"""
    return max(results, key=lambda k: results[k]["all"])


def develop():
    tune, _ = load_split()
    samples = []
    for name in sorted(tune):
        img = BarcodeImage.from_name(name, DATASET)
        samples += [make_sample(img, a) for a in ROTATIONS]
    print(f"development set: {len(samples)} images ({len(tune)} original, the rest rotated)")
    log = []

    # the two official methods on the same set, for reference
    print("\nofficial methods")
    for which in ("gxgy", "tensor"):
        d = BarcodeDetector(**TUNED[which])

        def official(img, valid, d=d, which=which):
            img.reset()
            d.compute_score(img)
            score = img.score_gxgy if which == "gxgy" else img.score
            finish(d, img, score, valid)
            return img.compute_iou()

        report(log, "official", which, evaluate_dev(samples, official))

    # stage 1: how to combine coherence and energy, and how to select
    print("\n1. coherence score: combination and selection rule")
    base = TUNED["tensor"]
    stage = {}
    for how in ("product", "sqrt", "gate50", "gate70", "gate85", "gate95"):
        for rule in ("shape", "stripes"):
            result = evaluate_dev(samples, lambda i, v: run_coherence(i, v, base, how, rule))
            stage[(how, rule)] = result
            report(log, "coherence", f"{how} + {rule}", result)
    how, rule = best_of(stage)

    # stage 1b: window and closing size for the winner (square, so no direction bias)
    print("\n1b. window and closing size")
    stage = {}
    for window in (15, 21, 27, 31):
        for close in (11, 21, 31):
            p = {**base, "window": window, "close_ksize": (close, close)}
            result = evaluate_dev(samples, lambda i, v: run_coherence(i, v, p, how, rule))
            stage[(window, close)] = result
            report(log, "coherence_size", f"{how} + {rule}, window {window}, close {close}", result)
    window, close = best_of(stage)
    coherence = {"how": how, "rule": rule, "window": window, "close": close}

    # stage 2: number of angles and the rule that picks between them
    print("\n2. rotate and retry on gx - gy")
    stage = {}
    for k in (1, 2, 3, 5):
        for pick in ("evidence", "stripes"):
            result = evaluate_dev(samples, lambda i, v: run_rotate(i, v, TUNED["gxgy"], k, pick))
            stage[(k, pick)] = result
            report(log, "rotate", f"top {k} angles, pick by {pick}", result)
    k, pick = best_of(stage)
    rotate = {"k": k, "rule": pick}

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "followup_dev_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)

    print("\nchosen on the development set")
    print("  coherence:", coherence)
    print("  rotate:   ", rotate)


def final():
    """one run of the chosen variants on the test split, next to the official ones"""
    _, test = load_split()
    c = {**TUNED["tensor"], "window": CHOSEN_COHERENCE["window"],
         "close_ksize": (CHOSEN_COHERENCE["close"],) * 2}

    def official(which):
        def run(img, valid):
            d = BarcodeDetector(**TUNED[which])
            img.reset()
            d.compute_score(img)
            finish(d, img, img.score_gxgy if which == "gxgy" else img.score, valid)
            return img.compute_iou()
        return run

    methods = {
        "gxgy (official)": official("gxgy"),
        "tensor (official)": official("tensor"),
        "coherence fix": lambda i, v: run_coherence(i, v, c, CHOSEN_COHERENCE["how"],
                                                    CHOSEN_COHERENCE["rule"]),
        "rotate and retry": lambda i, v: run_rotate(i, v, TUNED["gxgy"], CHOSEN_ROTATE["k"],
                                                    CHOSEN_ROTATE["rule"]),
    }

    # the real test photos, then rotated copies to measure tilt with more images
    rows = []
    for name in sorted(test):
        img = BarcodeImage.from_name(name, DATASET)
        for angle in ROTATIONS:
            sample, valid, _ = make_sample(img, angle)
            row = {"name": name, "added_rotation": angle, "gt_tilt": round(img.gt_tilt, 1)}
            for m, run in methods.items():
                row[m] = round(run(sample, valid), 4)
            rows.append(row)

    with open(OUT_DIR / "followup_test.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def cell(keep, m):
        v = np.array([r[m] for r in keep])
        hits = int(np.sum(v >= IOU_THRESH))
        return f"{hits}/{len(v)} = {100 * hits / len(v):.1f}% / {v.mean():.3f}"

    real = [r for r in rows if r["added_rotation"] == 0]
    groups = [("test photos (all)", real),
              ("tilt 0-15 deg", [r for r in real if r["gt_tilt"] < 15]),
              ("tilt 15-45 deg", [r for r in real if 15 <= r["gt_tilt"] < 45]),
              ("tilt 45-90 deg", [r for r in real if r["gt_tilt"] >= 45]),
              ("rotated copies (artificial)", [r for r in rows if r["added_rotation"] != 0])]

    lines = ["# Follow-up results on test", "",
             "**Added after the official test results had been seen.** Settings were chosen on",
             "the development set only. The official result stays `gxgy (official)`.", "",
             "Each cell: hits = detection rate / mean IoU.", "",
             "| images | " + " | ".join(methods) + " |", "|" + "---|" * (len(methods) + 1)]
    lines += [f"| {label} | " + " | ".join(cell(k, m) for m in methods) + " |" for label, k in groups]

    lines += ["", "## Changes against the official gxgy (test photos)", "",
              "| method | misses fixed | hits lost |", "|---|---|---|"]
    base = np.array([r["gxgy (official)"] >= IOU_THRESH for r in real])
    for m in list(methods)[1:]:
        now = np.array([r[m] >= IOU_THRESH for r in real])
        lines.append(f"| {m} | {int(np.sum(~base & now))} | {int(np.sum(base & ~now))} |")

    lines += ["", "## Remaining rotate-and-retry misses", ""]
    lines += [f"- {r['name']}: IoU {r['rotate and retry']:.2f}, tilt {r['gt_tilt']}"
              for r in real if r["rotate and retry"] < IOU_THRESH]

    text = "\n".join(lines) + "\n"
    (OUT_DIR / "followup_summary.md").write_text(text)
    print(text)


def figure():
    """bar chart by tilt from the saved test results, nothing is rerun"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(OUT_DIR / "followup_test.csv") as f:
        real = [r for r in csv.DictReader(f) if r["added_rotation"] == "0"]
    tilt = np.array([float(r["gt_tilt"]) for r in real])
    groups = [(f"{lo}-{min(hi, 90)} deg", (tilt >= lo) & (tilt < hi)) for lo, hi in ((0, 15), (15, 45), (45, 91))]
    groups.append(("all", np.ones(len(real), bool)))

    shown = {"gxgy (official)": "#0072B2", "tensor (official)": "#E69F00",
             "rotate and retry": "#009E73"}
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    x = np.arange(len(groups))
    for j, (m, color) in enumerate(shown.items()):
        hit = np.array([float(r[m]) >= IOU_THRESH for r in real])
        rates = [hit[keep].mean() for _, keep in groups]
        bars = ax.bar(x + (j - 1) * 0.27, rates, 0.27, label=m, color=color)
        ax.bar_label(bars, labels=[f"{100 * v:.0f}%" for v in rates], fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab}\n(n={keep.sum()})" for lab, keep in groups])
    ax.set_ylim(0, 1.3)
    ax.set_ylabel(f"detection rate (IoU >= {IOU_THRESH})")
    ax.set_title("Test split by tilt (rotate and retry added after the official run)")
    ax.legend(loc="upper center", ncol=3, fontsize=9)
    fig.savefig(OUT_DIR / "followup_figure.png", dpi=200)
    print("saved", OUT_DIR / "followup_figure.png")


def main():
    if "--figure" in sys.argv:
        figure()
    elif "--final" in sys.argv:
        final()
    else:
        develop()


if __name__ == "__main__":
    main()
