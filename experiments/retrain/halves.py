"""Cut the 800 train receipts into two halves. Look-alikes stay together, exactly as in the submitted split.

    python halves.py --out retrain
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from src import confidence, data
from src.config import CFG
from src.store import save_json


def make(rows):
    """([first half, second half], look-alike group of every receipt)"""
    gts = [data.truth({"ground_truth": t}) for t in rows["ground_truth"]]
    prints = [data.fingerprint(data.image_of(rows[i])) for i in range(len(gts))]
    groups, _ = data.group_lookalikes(prints, [data.text_key(g) for g in gts], [data.labels(g)["total"] for g in gts],
                                      CFG["split"]["duplicate_max_bits"])
    fold = confidence.folds(np.array(groups), k=2, seed=CFG["seed"])
    return [np.flatnonzero(fold == k).tolist() for k in (0, 1)], groups


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    save_json(Path(ap.parse_args().out) / "halves.json", make(data.load_cord("train"))[0])
