"""Read new receipts and write one row per amount.

    python predict.py --images <folder> --out predictions.csv

Columns: receipt_id (the file name), field, value, confidence, accepted.
Accepted uses the 5% threshold that was fixed on validation. Needs a 16 GB GPU, or a CPU and patience.
Nothing is sent anywhere. The open model is downloaded once from Hugging Face.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src import confidence, pipeline, readings, signals
from src.config import ARTIFACTS, CFG
from src.decide import accept
from src.final import as_text
from src.official import FIELDS
from src.store import load_json

KINDS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def find_images(folder):
    """Image files in the folder, in name order."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in KINDS)
    if not files:
        raise SystemExit(f"No images found in {folder}. Accepted types: {', '.join(sorted(KINDS))}")
    return files


def names_for(files):
    """File name without its ending, or the full name where two files would share one."""
    stems = [p.stem for p in files]
    return [p.name if stems.count(p.stem) > 1 else p.stem for p in files]


def read_one(decoder, img, model):
    """[(field, value, confidence)] for one image."""
    raw, look = readings.read_receipt(decoder, img), pipeline.look(img)
    picture = {k: np.nan if v is None else v for k, v in look["picture"].items()}
    x = signals.features(raw, look["words"], picture)
    conf = confidence.score(model, [{"x": x[f]} for f in FIELDS])
    return [(f, as_text(raw["fields"][f]["value"]), float(c)) for f, c in zip(FIELDS, conf)]


def main(argv=None, decoder=None):
    ap = argparse.ArgumentParser(description="Read receipts and score every answer.")
    ap.add_argument("--images", required=True, help="folder with receipt photos")
    ap.add_argument("--out", default="predictions.csv")
    a = ap.parse_args(argv)

    files = find_images(a.images)
    model = load_json(ARTIFACTS / "confidence_model.json")
    limit = load_json(ARTIFACTS / "phase_09_validation.json")["thresholds"]["method@0.05"]["threshold"]
    if model["reading_run"] != readings.run_key():
        raise SystemExit("The confidence model was fitted on readings from other settings. Restore configs/ and artifacts/.")
    if decoder is None:
        from src.decoder import Decoder, load
        decoder = Decoder(*load(CFG["extractor"]))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["receipt_id", "field", "value", "confidence", "accepted"])
        for k, (path, name) in enumerate(zip(files, names_for(files)), 1):
            try:
                with Image.open(path) as im:
                    img = ImageOps.exif_transpose(im).convert("RGB")       # phone photos store their rotation separately
            except Exception as error:                                     # unreadable file: five blanks for a person
                failed += 1
                print(f"{path.name}: cannot open ({error})", file=sys.stderr)
                answers = [(field, "", 0.0) for field in FIELDS]
            else:
                try:
                    answers = read_one(decoder, img, model)
                except FloatingPointError as error:                        # the model broke on this image: same treatment
                    failed += 1
                    print(f"{path.name}: could not be read ({error})", file=sys.stderr)
                    answers = [(field, "", 0.0) for field in FIELDS]
            for field, value, c in answers:
                w.writerow([name, field, value, repr(c), bool(accept([c], limit)[0])])
            f.flush()                                                      # a stopped run keeps what is finished
            print(f"{k}/{len(files)} {path.name}", flush=True)
    print(f"Wrote {5 * len(files)} rows to {a.out}" + (f". {failed} files could not be read" if failed else ""))


if __name__ == "__main__":
    main()
