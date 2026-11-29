"""make the fixed tune/test split

usage (from the project root):
    python utils/make_split.py              (writes split.json)
    python utils/make_split.py other.json   (writes somewhere else, to compare)
"""
import sys
import json
import random
from pathlib import Path

# evaluate.py lives next to this file
UTILS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UTILS_DIR))

from evaluate import EXCLUDE, DATASET, PROJECT_ROOT

SEED = 1390
N_TUNE = 100


def main():
    # every image name that is not excluded, in a fixed order
    names = sorted(p.stem for p in (DATASET / "Original").glob("*.png"))
    names = [n for n in names if n not in EXCLUDE]

    # seeded random sample for tuning, everything else is test
    tune = sorted(random.Random(SEED).sample(names, N_TUNE))
    test = [n for n in names if n not in set(tune)]

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "split.json"
    with open(out, "w") as f:
        json.dump({"seed": SEED, "tune": tune, "test": test}, f, indent=2)
    print(f"saved {out}: tune {len(tune)}, test {len(test)}")


if __name__ == "__main__":
    main()
