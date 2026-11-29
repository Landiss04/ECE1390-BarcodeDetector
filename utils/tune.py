"""coordinate-wise parameter search on the tune split only

usage (from the project root):  python utils/tune.py

writes results/tuning_log.csv (every trial) and results/tuning_notes.md
"""
import sys
import csv
from pathlib import Path
import numpy as np

# evaluate.py and detector.py live next to this file
UTILS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UTILS_DIR))

from detector import BarcodeImage, BarcodeDetector
from evaluate import load_split, IOU_THRESH, DATASET, OUT_DIR

# starting values (the defaults before tuning)
START = {"blur_ksize": 5, "sobel_ksize": 3, "window": 21,
         "close_ksize": (21, 21), "open_ksize": (7, 7),
         "min_area_frac": 0.01, "min_rect": 0.5, "aspect_range": (1.0, 6.0)}

# values tried for each parameter, searched in this order (sobel stays fixed)
GRID = {
    "window": [11, 15, 21, 27, 31],
    "close_ksize": [(11, 11), (15, 15), (21, 21), (27, 27), (31, 31), (21, 7), (31, 11)],
    "open_ksize": [(3, 3), (5, 5), (7, 7), (11, 11), (15, 15)],
    "blur_ksize": [3, 5, 7, 9],
    "min_area_frac": [0.005, 0.01, 0.02, 0.04],
    "min_rect": [0.4, 0.5, 0.6, 0.7],
    "aspect_range": [(1.0, 4.0), (1.0, 6.0), (1.0, 8.0), (1.0, 10.0), (1.2, 6.0)],
}

# these values sit outside the ordered sequence, so they have no neighbours
STANDALONE = {(21, 7), (31, 11), (1.2, 6.0)}

PASSES = 2          # times through the parameter list
MIN_GAIN = 0.005    # mean iou gain needed to move when the hit count ties

# score maps only depend on blur, sobel and window, so compute each set once
CACHE = {}


def score_maps(images, params):
    """return both score maps for every image, reusing earlier work"""
    key = (params["blur_ksize"], params["sobel_ksize"], params["window"])
    if key not in CACHE:
        detector = BarcodeDetector(**params)
        maps = []
        for img in images:
            detector.compute_score(img)
            maps.append((img.score_gxgy, img.score))
            img.reset()   # free the intermediate arrays
        CACHE[key] = maps
    return CACHE[key]


def run_trial(images, which, params):
    """hits and mean iou of one parameter set, with shape based selection"""
    detector = BarcodeDetector(**params)
    ious = []
    for img, (gxgy, tensor) in zip(images, score_maps(images, params)):
        # same steps as detect(), but starting from the cached score maps
        img.reset()
        img.score_gxgy, img.score = gxgy, tensor
        detector.segment(img, which)
        detector.morph(img)
        detector.pick_shape(img, img.opened)
        ious.append(img.compute_iou())
        img.reset()
    ious = np.array(ious)
    return int(np.sum(ious >= IOU_THRESH)), float(ious.mean())


def neighbour_average(values, results, i):
    """average (hits, mean iou) of value i and the values next to it"""
    if values[i] in STANDALONE:
        return results[i]
    near = [results[j] for j in (i - 1, i, i + 1)
            if 0 <= j < len(values) and values[j] not in STANDALONE]
    return tuple(np.mean(near, axis=0))


def choose(values, results, current):
    """the fixed decision rule, written before any trial was run

    a value can replace the current one only if it gets more hits, or the same
    hits and at least MIN_GAIN more mean iou. among those, take the one whose
    neighbours also score best, so a single lucky peak does not win
    """
    cur_hits, cur_iou = results[values.index(current)]
    better = [i for i, (h, m) in enumerate(results)
              if h > cur_hits or (h == cur_hits and m >= cur_iou + MIN_GAIN)]
    if not better:
        return current
    return values[max(better, key=lambda i: neighbour_average(values, results, i))]


def search(images, which, log):
    """coordinate-wise search for one score map"""
    params = dict(START)
    for p in range(1, PASSES + 1):
        changed = False
        for name, values in GRID.items():
            # try every value of this parameter with the others held fixed
            results = []
            for v in values:
                trial = {**params, name: v}
                hits, miou = run_trial(images, which, trial)
                results.append((hits, miou))
                log.append({"method": which, "pass": p, "varied": name, **trial,
                            "hits": hits, "n": len(images), "mean_iou": round(miou, 4)})

            best = choose(values, results, params[name])
            if best != params[name]:
                print(f"  {which} pass {p}: {name} {params[name]} -> {best}")
                params[name] = best
                changed = True
        if not changed:
            break
    return params, run_trial(images, which, params)


def main():
    # only the tune names are ever loaded
    tune, _ = load_split()
    images = [BarcodeImage.from_name(n, DATASET) for n in sorted(tune)]

    log, final, start = [], {}, {}
    for which in ("gxgy", "tensor"):
        start[which] = run_trial(images, which, START)
        final[which] = search(images, which, log)

    # every trial, one row each
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "tuning_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)

    # the headline method is picked from tune results only
    headline = max(final, key=lambda w: final[w][1])

    # short note for the report
    n = len(images)
    lines = ["# Tuning notes", "",
             f"- tune split only (n={n}), shape based selection, sobel fixed at 3",
             f"- coordinate-wise search, at most {PASSES} passes, {len(log)} trials",
             f"- rule: more hits, or same hits and mean IoU gain >= {MIN_GAIN};"
             " ties between candidates go to the best neighbour average",
             f"- headline method (from tune only): **{headline}**", "",
             "## Values tried", ""]
    lines += [f"- {k}: {v}" for k, v in GRID.items()]
    for which, (params, (hits, miou)) in final.items():
        h0, m0 = start[which]
        lines += ["", f"## {which}", "",
                  f"- before: {h0}/{n} hits, mean IoU {m0:.3f}",
                  f"- after: {hits}/{n} hits, mean IoU {miou:.3f}",
                  f"- chosen: {params}"]
    text = "\n".join(lines) + "\n"
    (OUT_DIR / "tuning_notes.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
