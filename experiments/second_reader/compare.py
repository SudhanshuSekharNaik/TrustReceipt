"""Measure both fixes on part C of train (600 receipts). No GPU, no validation, no test.

    TR_CACHE=/path/to/TrustReceipt-cache python experiments/second_reader/compare.py --second /path/to/second/granite
"""
import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from second import add_third, doubts, repeats, suggest, with_reader

from src import bootstrap, confidence, data, decide, pipeline
from src.config import CACHE, CFG
from src.official import FIELDS, aurc, normalise
from src.signals import DESIGN
from src.store import load_json, save_json


def check_suggestions(ids, raws, looks, labs):
    """One line per suggested amount: was the old one right, and is the new one right?"""
    lines = []
    for i, raw, look in zip(ids, raws, looks):
        old = {f: raw["fields"][f]["value"] for f in FIELDS}
        for f, new in suggest(old, look["words"], raw["text_b"], raw["finished_b"]).items():
            before, after = normalise(old[f]) == labs[i][f], normalise(new) == labs[i][f]
            result = "fixed" if after and not before else "would break" if before and not after else "still wrong"
            lines.append({"id": i, "field": f, "old": normalise(old[f]), "new": normalise(new), "label": labs[i][f], "result": result})
    return lines


def check_scores(name, conf, rows, base=None, draws=None):
    """Ranking quality, and what happens when thresholds are chosen on 100 receipts and used on the rest."""
    y = np.array([r["correct"] for r in rows], float)
    out = {"name": name, "aurc": aurc(conf, y)}
    for target in (0.05, 0.02):
        runs = decide.rehearse(conf, y, [r["id"] for r in rows], [r["group"] for r in rows], target, times=200)
        errors = [e for _, e in runs if e is not None]
        out[f"at_{target}"] = {"coverage": float(np.mean([c for c, _ in runs])), "error": float(np.mean(errors)) if errors else None}
    if base is not None:
        diff, low, high = bootstrap.compare_aurc(conf, base, y, draws)
        out["change"] = {"difference": diff, "low": low, "high": high, "verdict": bootstrap.verdict(low, high)}
    return out


def load_part_c(train_labels):
    """(ids, raws, looks, labs, groups) from the saved readings."""
    gts = [data.truth({"ground_truth": text}) for text in train_labels]
    labs = [data.labels(gt) for gt in gts]
    images = load_json(CACHE / "phase1" / "images.json")
    groups, _ = data.group_lookalikes([int(x["print"]) for x in images], [data.text_key(g) for g in gts],
                                      [lab["total"] for lab in labs], CFG["split"]["duplicate_max_bits"])
    ids = data.part("C")
    raws, looks = pipeline.load_all(ids, "train")
    return ids, raws, looks, labs, groups


def compare_readers(ids, raws, looks, labs, groups, texts):
    """The submitted recipe, the same with the new reader instead, and the same with it added."""
    rows = pipeline.table(raws, looks, ids, labs, groups)
    swapped = pipeline.table([with_reader(r, texts[i]) for i, r in zip(ids, raws)], looks, ids, labs, groups)
    added = add_third(copy.deepcopy(rows), texts)
    draws = bootstrap.resamples([r["group"] for r in rows])
    base = confidence.held_out(rows)
    return {
        "scores": [check_scores("Qwen reads twice (submitted)", base, rows),
                   check_scores("new reader instead", confidence.held_out(swapped), swapped, base, draws),
                   check_scores("new reader added", confidence.held_out(added, [*DESIGN, "third"]), added, base, draws)],
        "repeats": {"Qwen": repeats(rows), "new": repeats(swapped)},
        "doubts": {"Qwen": doubts(rows), "new": doubts(swapped)},
    }


def show_suggestions(lines, wrong):
    """Filling a blank is riskier than correcting a number, so the two are counted apart."""
    kinds = {"corrects a number": [x for x in lines if x["old"]], "fills a blank": [x for x in lines if not x["old"]]}
    count = {kind: {k: sum(x["result"] == k for x in some) for k in ("fixed", "still wrong", "would break")} for kind, some in kinds.items()}
    print(f"SUGGESTIONS: {len(lines)} amounts on {len({x['id'] for x in lines})} receipts ({wrong} wrong amounts in all)")
    print(f"  {'':18s} {'fixed':>6s} {'still wrong':>12s} {'would break':>12s}")
    for kind, n in count.items():
        print(f"  {kind:18s} {n['fixed']:6d} {n['still wrong']:12d} {n['would break']:12d}")
    for x in lines:
        print(f"  receipt {x['id']:3d} {x['field']:9s} {x['old'] or 'blank':>10s} -> {x['new']:>10s}   label {x['label'] or 'blank':>10s}   {x['result']}")
    return count


def show_readers(r):
    print("SECOND READER (scores come from receipts the model did not train on)")
    print(f"  {'':30s} {'AURC':>7s}   {'5%: accepted, error':>20s}   {'2%: accepted, error':>20s}")
    pc = lambda a: f"{100 * a['coverage']:.1f}%, " + ("none" if a["error"] is None else f"{100 * a['error']:.1f}%")
    for s in r["scores"]:
        print(f"  {s['name']:30s} {s['aurc']:7.4f}   {pc(s['at_0.05']):>20s}   {pc(s['at_0.02']):>20s}")
        if "change" in s:
            c = s["change"]
            print(f"  {'':30s} change {c['difference']:+.4f} [{c['low']:+.4f}, {c['high']:+.4f}]: {c['verdict']}")
    for who in ("Qwen", "new"):
        (a, n), (d, m) = r["repeats"][who], r["doubts"][who]
        print(f"  {who:5s} agreed with {a} of {n} wrong answers, and disagreed with {d} of {m} right ones")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--second", help="folder with the new reader's answers for part C")
    ap.add_argument("--out", default="experiments/second_reader/results.json")
    a = ap.parse_args()

    ids, raws, looks, labs, groups = load_part_c(data.load_cord("train")["ground_truth"])
    wrong = sum(normalise(r["fields"][f]["value"]) != labs[i][f] for i, r in zip(ids, raws) for f in FIELDS)
    lines = check_suggestions(ids, raws, looks, labs)
    result = {"receipts": len(ids), "wrong": wrong, "suggestions": show_suggestions(lines, wrong), "lines": lines}

    folder = Path(a.second) if a.second else None
    if folder and all((folder / f"{i:04d}.json").exists() for i in ids):
        print()
        result["reader"] = folder.name
        result.update(compare_readers(ids, raws, looks, labs, groups, {i: load_json(folder / f"{i:04d}.json") for i in ids}))
        show_readers(result)
    else:
        print("\nThe new reader's answers for part C are not here yet, so only the suggestions were measured.")
    save_json(a.out, result)


if __name__ == "__main__":
    main()
