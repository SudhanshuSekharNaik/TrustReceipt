"""Is the retrained Qwen better than version 2? All 800 train receipts, each read by a model that never saw it. No GPU."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/threshold"), str(ROOT / "experiments/blank_step"), str(Path(__file__).resolve().parent)]

import numpy as np
from blank import held_out, prepare
from threshold import careful, describe, repeat

from src import bootstrap, confidence, data, pipeline, readings
from src.config import CACHE, CFG
from src.official import FIELDS, aurc, normalise
from src.store import load_json, save_json

NAMES = ("submitted", "version 2", "retrained")


def load(out):
    """(three lists of rows for each half, groups). The rows of the three systems are in the same order."""
    gts = [data.truth({"ground_truth": t}) for t in data.load_cord("train")["ground_truth"]]
    labs = [data.labels(g) for g in gts]
    images = load_json(CACHE / "phase1" / "images.json")
    groups, _ = data.group_lookalikes([int(x["print"]) for x in images], [data.text_key(g) for g in gts],
                                      [lab["total"] for lab in labs], CFG["split"]["duplicate_max_bits"])
    halves = load_json(Path(out) / "halves.json")
    assert sorted(halves[0] + halves[1]) == list(range(len(gts))), "The halves do not cover train once"
    assert not {groups[i] for i in halves[0]} & {groups[i] for i in halves[1]}, "Look-alikes are in both halves"
    rows = []
    for ids in halves:
        old, looks = pipeline.load_all(ids, "train")
        new = [{**r, **load_json(Path(out) / "read" / f"{i:04d}.json")} for i, r in zip(ids, old)]        # Reading B stays the old one
        rows.append((pipeline.table(old, looks, ids, labs, groups), pipeline.table(new, looks, ids, labs, groups),
                     {i: look["words"] for i, look in zip(ids, looks)}))
    return rows


def systems(rows):
    """{name: (rows, confidences)}. No score comes from a model that saw its receipt.

    The first Qwen never learned from train, so its helpers may use both halves. The confidence of a retrained Qwen is learned
    inside the half it read, because the other half taught it.
    """
    old, words = rows[0][0] + rows[1][0], rows[0][2] | rows[1][2]
    new, conf = rows[0][1] + rows[1][1], np.concatenate([confidence.held_out(new) for _, new, _ in rows])
    return {"submitted": (old, confidence.held_out(old)), "version 2": held_out(prepare(old, words)), "retrained": (new, conf)}


def difference(a, b, draws):
    """What b changes against a: accuracy and AURC, each with its 95% interval."""
    (ra, ca), (rb, cb) = a, b
    y, z = np.array([r["correct"] for r in ra], float), np.array([r["correct"] for r in rb], float)
    return {"fixed": int(((z == 1) & (y == 0)).sum()), "broken": int(((z == 0) & (y == 1)).sum()),
            "accuracy": [float(z.mean() - y.mean()), *bootstrap.interval([z[d].mean() - y[d].mean() for d in draws])],
            "aurc": [aurc(cb, z) - aurc(ca, y), *bootstrap.interval([aurc(cb[d], z[d]) - aurc(ca[d], y[d]) for d in draws])]}


def keep(d):
    return d["accuracy"][1] > 0 and d["aurc"][0] <= 0


def main(out, results):
    got, result = systems(load(out)), {}
    first = got["submitted"][0]
    assert all([(r["id"], r["field"], r["label"]) for r in rows] == [(r["id"], r["field"], r["label"]) for r in first] for rows, _ in got.values())
    ids, groups = np.array([r["id"] for r in first]), np.array([r["group"] for r in first])
    print(f"\n{len(first)} answers. The submitted reader has {sum(not r['correct'] for r in first)} wrong (it should say 238)\n")
    print("system      wrong  accuracy    AURC   " + "".join(f"{f:>10s}" for f in FIELDS))
    for name, (rows, conf) in got.items():
        ok = np.array([r["correct"] for r in rows], bool)
        fields = {f: int(sum(not r["correct"] for r in rows if r["field"] == f)) for f in FIELDS}
        result[name] = {"wrong": int((~ok).sum()), "aurc": aurc(conf, ok), "fields": fields}
        print(f"{name:10s} {(~ok).sum():6d} {100 * ok.mean():8.1f}%  {aurc(conf, ok):.4f}   " + "".join(f"{n:10d}" for n in fields.values()) + "   wrong by field")

    print("\nTARGETS (careful threshold chosen on 400 receipts, used on the others, 200 tries)")
    for target in (0.05, 0.02):
        for name, (rows, conf) in got.items():
            tries = repeat(conf, np.array([r["correct"] for r in rows], bool), ids, groups, target, careful, 400)
            d = result[name][str(target)] = {**describe(tries, target), "nothing": float(np.mean([c == 0 for c, _ in tries]))}
            error = "none" if d["error"] is None else f"{100 * d['error']:.1f}%"
            print(f"  {100 * target:.0f}%  {name:10s} accepts {100 * d['coverage']:5.1f}%, error {error:>5s}, kept in {100 * d['kept']:.0f}% of tries, nothing accepted in {100 * d['nothing']:.0f}%")

    draws = bootstrap.resamples(groups)
    for a, b in (("submitted", "retrained"), ("version 2", "retrained")):
        d = result[f"{a} -> {b}"] = difference(got[a], got[b], draws)
        print(f"\n{a} -> {b}: fixed {d['fixed']}, broken {d['broken']}")
        print("  accuracy {:+.2f} points [{:+.2f}, {:+.2f}]".format(*(100 * x for x in d["accuracy"])))
        print("  AURC     {:+.5f} [{:+.5f}, {:+.5f}]".format(*d["aurc"]))

    rows, conf = got["retrained"]
    print(f"\nAnswers the retrained reader could not give: {sum(r['x']['unread'] for r in rows)}")
    wrong = sorted((k for k, r in enumerate(rows) if not r["correct"]), key=lambda k: -conf[k])
    print("\nThe retrained reader's most confident mistakes:")
    for k in wrong[:15]:
        r = rows[k]
        print(f"  receipt {r['id']:3d} {r['field']:9s} said {normalise(r['value']) or 'blank':>9s}  label {r['label'] or 'blank':>9s}  confidence {conf[k]:.3f}")
    result["mistakes"] = [[rows[k]["id"], rows[k]["field"], normalise(rows[k]["value"]), rows[k]["label"], float(conf[k])] for k in wrong]
    for k in (0, 1):
        t = load_json(Path(out) / f"training_{k}.json")
        print(f"training {k}: loss by epoch {', '.join(f'{x:.3f}' for x in t['loss'])}, {t['minutes']:.0f} minutes, {t['peak_gb']:.1f} GB")
    result["keep"] = bool(keep(result["version 2 -> retrained"]))
    print("\nDECISION:", "KEEP the retrained Qwen" if result["keep"] else "not better than version 2, so version 2 stays")
    print("The intervals cover the choice of receipts. They do not cover the luck of one training run.")
    save_json(results, result)


if __name__ == "__main__":
    main(*sys.argv[1:3])
