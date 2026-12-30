"""CORD v2: guarded loading, look-alike detection, and the R / C1 / C2 split of train."""
import hashlib
import io
import json
from collections import defaultdict

import numpy as np
from PIL import Image

from .config import ARTIFACTS, CFG
from .official import FIELDS, label
from .store import load_json, save_json

FROZEN = ARTIFACTS / "frozen_manifest.json"
SPLITS = ARTIFACTS / "splits.json"


class TestIsLocked(RuntimeError):
    __test__ = False


def load_cord(split):
    """Rows of one published split, in published order. Downloads only that split's files."""
    if split == "test" and not FROZEN.exists():
        raise TestIsLocked("Test stays closed until Phase 9 writes artifacts/frozen_manifest.json.")
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    d = CFG["dataset"]
    folder = snapshot_download(d["name"], repo_type="dataset", revision=d["revision"],
                               allow_patterns=[f"data/{split}-*.parquet"])
    from pathlib import Path
    files = sorted(str(p) for p in Path(folder).glob(f"data/{split}-*.parquet"))
    ds = Dataset.from_parquet(files)
    if len(ds) != d["sizes"][split]:
        raise ValueError(f"{split}: expected {d['sizes'][split]} receipts, found {len(ds)}")
    return ds


def image_of(row):
    im = row["image"]
    if isinstance(im, dict):                       # raw bytes when the image type was not decoded
        im = Image.open(io.BytesIO(im["bytes"]))
    return im.convert("RGB")


def truth(row):
    return json.loads(row["ground_truth"])


def labels(gt):
    return {f: label(gt["gt_parse"], f) for f in FIELDS}


# ---------- look-alikes ----------
def fingerprint(img):
    """64-bit difference hash: is each cell of a tiny grey image brighter than the next?"""
    g = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), int)
    return sum(1 << int(i) for i in np.flatnonzero((g[:, 1:] > g[:, :-1]).ravel()))


def text_key(gt):
    """Same menu and same amounts means the same purchase, even if photographed twice."""
    return hashlib.sha256(json.dumps(gt["gt_parse"], sort_keys=True).encode()).hexdigest()


def group_lookalikes(prints, keys, totals, max_bits):
    """(group number per receipt, matching pairs). Linked receipts share a group.

    Linked: identical labels, or a close fingerprint AND the same total. The fingerprint alone is not
    enough, because most receipts are white strips that look alike at 9 x 8 pixels.
    """
    up = list(range(len(prints)))

    def find(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    pairs = []
    for i in range(len(prints)):
        for j in range(i):
            bits = (prints[i] ^ prints[j]).bit_count()
            if keys[i] == keys[j] or (bits <= max_bits and totals[i] and totals[i] == totals[j]):
                pairs.append({"a": j, "b": i, "bits": bits, "same_labels": keys[i] == keys[j]})
                up[find(i)] = find(j)
    return [find(i) for i in range(len(prints))], pairs


# ---------- internal split ----------
def make_split(groups, sizes, seed):
    """Randomly fill the parts to their exact sizes without ever cutting a group."""
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    rng = np.random.default_rng(seed)
    order = [members[g] for g in sorted(members)]
    order = [order[k] for k in rng.permutation(len(order))]
    order.sort(key=len, reverse=True)              # stable: big groups first, singles fill the gaps
    room, out = dict(sizes), {k: [] for k in sizes}
    for m in order:
        fits = [k for k in room if room[k] >= len(m)]
        if not fits:
            raise ValueError(f"A look-alike group of {len(m)} does not fit. Lower duplicate_max_bits and look at the pairs.")
        w = np.array([room[k] for k in fits], float)
        k = fits[rng.choice(len(fits), p=w / w.sum())]
        out[k] += m
        room[k] -= len(m)
    if any(room.values()):
        raise ValueError("Part sizes do not add up to the number of receipts.")
    return {k: sorted(v) for k, v in out.items()}


def save_split(parts, meta, path=SPLITS):
    """Written once. A different split later would mix tuned and untouched receipts."""
    new = {"parts": parts, **meta}
    if path.exists():
        if load_json(path)["parts"] != parts:
            raise RuntimeError(f"{path.name} already exists and differs. Keep it, or delete it by hand and restart from Phase 1.")
        return False
    save_json(path, new)
    return True


def part(name, path=SPLITS):
    p = load_json(path)["parts"]
    return sorted(p["C1"] + p["C2"]) if name == "C" else p[name]


def ensure_split(train, gts, labs):
    """Load the saved split, or make it (Phase 1 does the same with more checks)."""
    if not SPLITS.exists():
        prints = [fingerprint(image_of(train[i])) for i in range(len(train))]
        c = CFG["split"]
        groups, _ = group_lookalikes(prints, [text_key(g) for g in gts], [r["total"] for r in labs], c["duplicate_max_bits"])
        save_split(make_split(groups, {k: c[k] for k in ("R", "C1", "C2")}, CFG["seed"]),
                   {"seed": CFG["seed"], "revision": CFG["dataset"]["revision"], "duplicate_max_bits": c["duplicate_max_bits"]})
    return load_json(SPLITS)["parts"]
