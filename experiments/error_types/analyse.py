"""Sort the mistakes, count which are caught, test the two new checks, and ask how far the error targets are. No GPU."""
import copy
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/threshold"), str(Path(__file__).resolve().parent)]

import numpy as np
from errors import KINDS, add_checks, kind, places
from threshold import careful, describe, repeat

from src import bootstrap, confidence, data, ocr, pipeline
from src.config import CACHE, CFG
from src.official import FIELDS, aurc
from src.signals import DESIGN
from src.store import load_json, save_json

LIMITS = {"submitted 5%": 0.05905449729282957, "careful 5%": 0.3220, "careful 2%": 0.9622}     # the careful ones come from these receipts


def load():
    texts = data.load_cord("train")["ground_truth"]
    gts = [data.truth({"ground_truth": t}) for t in texts]
    labs = [data.labels(g) for g in gts]
    images = load_json(CACHE / "phase1" / "images.json")
    groups, _ = data.group_lookalikes([int(x["print"]) for x in images], [data.text_key(g) for g in gts],
                                      [lab["total"] for lab in labs], CFG["split"]["duplicate_max_bits"])
    ids = data.part("C")
    raws, looks = pipeline.load_all(ids, "train")
    return pipeline.table(raws, looks, ids, labs, groups), {i: look["words"] for i, look in zip(ids, looks)}


def main(out):
    out = Path(out)
    rows, words = load()
    conf = confidence.held_out(rows)                                     # from models that never saw the receipt
    y = np.array([r["correct"] for r in rows], float)
    draws = bootstrap.resamples([r["group"] for r in rows])
    wrong = []
    for r, c in zip(rows, conf):
        if not r["correct"]:
            printed = ocr.amounts(words[r["id"]])
            wrong.append({"receipt": r["id"], "field": r["field"], "said": r["value"], "label": r["label"], "confidence": float(c),
                          "kind": kind(r["field"], r["value"], r["label"], printed),
                          "label_on_its_line": bool(r["label"]) and places(r["label"], r["field"], printed)[0]})
    n = len(wrong)
    print(f"{len(rows)} answers, {n} wrong ({100 * n / len(rows):.1f}%). With the right saved readings it says 190.\n\n1. WHAT KIND OF MISTAKE, AND IS IT CAUGHT?")
    print(f"  {'kind':24s} {'count':>5s} {'share':>6s}  {'right one was there':>20s}   " + "   ".join(f"caught at {k}" for k in LIMITS))
    table = {}
    for k in KINDS:
        these = [w for w in wrong if w["kind"] == k]
        caught = {name: sum(w["confidence"] < t for w in these) for name, t in LIMITS.items()}
        there = sum(w["label_on_its_line"] for w in these)
        table[k] = {"count": len(these), "caught": caught, "right_one_was_there": there}
        print(f"  {k:24s} {len(these):5d} {100 * len(these) / n:5.0f}%  {there:20d}   " + "   ".join(f"{c:{10 + len(name)}d}" for name, c in caught.items()))
    good = conf[y == 1]
    print(f"  {'right answers sent back':24s} {len(good):5d}" + " " * 32 + "   ".join(f"{int((good < t).sum()):{10 + len(name)}d}" for name, t in LIMITS.items()))
    print("  'right one was there': OCR sees the labelled amount on a line of that field, so the model had a chance to take it.")
    print("\n  Count by field   " + "".join(f"{f:>10s}" for f in FIELDS))
    for k in KINDS:
        print(f"  {k:24s}" + "".join(f"{sum(w['kind'] == k and w['field'] == f for w in wrong):10d}" for f in FIELDS))

    print("\n2. DO TWO NEW CHECKS HELP THE CONFIDENCE? (amounts unchanged)")
    more = add_checks(copy.deepcopy(rows), words)
    for c in ("named_other", "one_digit_off"):
        on = [r for r in more if r["x"][c] == 1]
        print(f"  {c:14s} is raised {len(on):3d} times, {sum(not r['correct'] for r in on)} of those answers are wrong")
    new = confidence.held_out(more, [*DESIGN, "new"])
    d, low, high = bootstrap.compare_aurc(new, conf, y, draws)
    print(f"  as submitted   AURC {aurc(conf, y):.4f}\n  + new checks   AURC {aurc(new, y):.4f}, change {d:+.5f} [{low:+.5f}, {high:+.5f}]:",
          "KEEP" if high < 0 else "not shown to help")

    print("\n3. HOW FAR ARE THE TARGETS? (careful threshold chosen on 400 receipts, used on the others, 200 tries)")
    ids, groups = np.array([r["id"] for r in rows]), np.array([r["group"] for r in rows])
    targets = {}
    for title, score in (("as submitted", conf), ("+ new checks", new)):
        for target in (0.05, 0.02):
            tries = repeat(score, y.astype(bool), ids, groups, target, careful, 400)
            r = {**describe(tries, target), "nothing_accepted": float(np.mean([c == 0 for c, _ in tries]))}
            targets[f"{title} {target}"] = r
            error = "none" if r["error"] is None else f"{100 * r['error']:.1f}%"
            print(f"  {title:13s} target {100 * target:.0f}%: accepts {100 * r['coverage']:5.1f}%, error {error:>5s}, kept in {100 * r['kept']:.0f}% of tries, "
                  f"nothing accepted in {100 * r['nothing_accepted']:.0f}%")
    print("  'as submitted' should match the follow-up README: 96.5% and 3.9%, then 58.0% and 1.2%.")

    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "error_types.json", {"answers": len(rows), "wrong": n, "kinds": table, "targets": targets,
                                         "checks": {"before": aurc(conf, y), "after": aurc(new, y), "change": d, "low": low, "high": high}})
    with open(out / "wrong_answers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(wrong[0]) if wrong else ["receipt"])
        w.writeheader()
        w.writerows(sorted(wrong, key=lambda e: -e["confidence"]))
    return sorted(wrong, key=lambda e: -e["confidence"])


if __name__ == "__main__":
    main(sys.argv[1])
