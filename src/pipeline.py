"""One path from image to signals, used for validation, test, stress and later predict.py."""
import numpy as np

from . import audit, baseline, data, ocr, readings, signals
from .config import CACHE
from .official import stress
from .store import load_json, resume


def folders(split, stressed=False):
    """(readings, OCR) folders of a split. Stressed images have their own."""
    name = f"{split}_stress" if stressed else split
    return CACHE / readings.run_key() / name, CACHE / "ocr" / name


def look(img):
    """What the CPU side needs from one image: OCR words and three quality numbers."""
    words = ocr.run_ocr(img)
    picture = {k: v for k, v in audit.image_stats(img).items() if k in ("sharpness", "contrast")}
    picture["tilt"] = abs(float(np.degrees(ocr.tilt(words)))) if words else None
    return {"words": words, "picture": picture}


def read_all(dataset, ids, split, get_decoder, stressed=False):
    """Read and OCR every receipt. Finished ones are skipped. The model loads only if something is missing."""
    read, seen = folders(split, stressed)

    def image(i):
        img = data.image_of(dataset[i])
        return stress(img) if stressed else img

    print("Reading with the model")
    raws = resume(ids, lambda i: read / f"{i:04d}.json", lambda i: readings.read_receipt(get_decoder(), image(i)), every=10)
    print("Reading with OCR")
    looks = resume(ids, lambda i: seen / f"{i:04d}.json", lambda i: look(image(i)))
    return raws, looks


def load_all(ids, split, stressed=False):
    read, seen = folders(split, stressed)
    return [load_json(read / f"{i:04d}.json") for i in ids], [load_json(seen / f"{i:04d}.json") for i in ids]


def table(raws, looks, ids, labs, groups):
    """One row per answer: value, label, correct, baseline scores, inputs and look-alike group."""
    rows = baseline.add(readings.answers(raws, ids, labs), raws, ids)
    x = {i: signals.features(raw, look["words"], {k: np.nan if v is None else v for k, v in look["picture"].items()})
         for i, raw, look in zip(ids, raws, looks)}
    for r in rows:
        r["x"], r["group"] = x[r["id"]][r["field"]], groups[r["id"]]
    return rows
