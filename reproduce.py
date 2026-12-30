"""From a clean machine to the main results table.

    python reproduce.py --quick     the table from the saved predictions/ files. No GPU, a few minutes.
    python reproduce.py             reads the 100 test receipts again, clean and stressed. One 16 GB GPU, about an hour.
    python reproduce.py --scratch   also reads train and validation, refits the confidence model and the thresholds. About 4 hours.

The last two write to reproduced/ and never overwrite the submitted files. Stopped runs continue where they were.
"""
import argparse

import numpy as np

from src import baseline, confidence, data, decide, final, pipeline, table
from src.config import ARTIFACTS, CFG, REPORT, ROOT, set_seed
from src.official import aurc
from src.store import load_json, save_json


def labelled(split):
    ds = data.load_cord(split)
    gts = [data.truth({"ground_truth": text}) for text in ds["ground_truth"]]
    return ds, gts, [data.labels(gt) for gt in gts]


def grouped(ds, gts, labs):
    """Look-alike receipts share a number, so resampling and folds keep them together."""
    prints = [data.fingerprint(data.image_of(ds[i])) for i in range(len(ds))]
    return data.group_lookalikes(prints, [data.text_key(g) for g in gts], [r["total"] for r in labs], CFG["split"]["duplicate_max_bits"])[0]


def decoder_when_needed():
    made = []

    def get():
        if not made:
            from src.decoder import Decoder, load
            made.append(Decoder(*load(CFG["extractor"])))
        return made[0]
    return get


def refit(get_decoder):
    """Confidence model from part C of train, baseline version and thresholds from validation."""
    ds, gts, labs = labelled("train")
    ids = data.part("C")
    rows = pipeline.table(*pipeline.read_all(ds, ids, "train", get_decoder), ids, labs, grouped(ds, gts, labs))
    model = confidence.fit(rows)

    ds, gts, labs = labelled("validation")
    ids = list(range(len(ds)))
    rows = pipeline.table(*pipeline.read_all(ds, ids, "validation", get_decoder), ids, labs, grouped(ds, gts, labs))
    y = np.array([r["correct"] for r in rows])
    kind = min(baseline.KINDS, key=lambda k: aurc([r[k] for r in rows], y))
    scores = {"baseline": np.array([r[kind] for r in rows]), "method": confidence.score(model, rows)}
    return model, kind, {f"{who}@{t}": decide.threshold(c, y, t) for who, c in scores.items() for t in CFG["targets"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scratch", action="store_true")
    a = ap.parse_args(argv)
    set_seed()

    saved = load_json(ARTIFACTS / "phase_09_validation.json")
    model, kind = load_json(ARTIFACTS / "confidence_model.json"), saved["baseline_kind"]
    limits = {name: x["threshold"] for name, x in saved["thresholds"].items()}
    folder, out = ROOT / "predictions", REPORT / "results_table.md"
    get_decoder = decoder_when_needed()
    if a.scratch:
        model, kind, limits = refit(get_decoder)
        save_json(ROOT / "reproduced" / "refit.json", {"model": model, "baseline_kind": kind, "thresholds": limits})

    test, gts, labs = labelled("test")
    groups = grouped(test, gts, labs)
    if not a.quick:
        folder, out = ROOT / "reproduced", ROOT / "reproduced" / "results_table.md"
        ids = list(range(len(test)))
        for name, stressed in (("clean", False), ("stress", True)):
            print(name.upper())
            rows = pipeline.table(*pipeline.read_all(test, ids, "test", get_decoder, stressed), ids, labs, groups)
            for who, c in (("baseline", np.array([r[kind] for r in rows])), ("method", confidence.score(model, rows))):
                final.write_csv(folder / f"{who}_{name}.csv", rows, c, limits[f"{who}@0.05"])
    lines = table.build(folder, labs, groups, limits)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nWritten to", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
