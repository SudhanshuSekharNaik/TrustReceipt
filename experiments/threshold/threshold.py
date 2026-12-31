"""Follow-up: does choosing the threshold on more receipts keep the error target better?

The submitted thresholds came from 100 validation receipts. They were easier than test, so the thresholds were too low.
Here every step uses part C of train (600 receipts). The test set is not used, and no submitted file changes.
Each confidence comes from a model that did not train on that receipt.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src import confidence, data, decide, pipeline
from src.config import ARTIFACTS, CACHE, CFG
from src.store import load_json, save_json

TARGETS = (0.05, 0.02)
SIZES = (100, 200, 400)            # receipts used to choose the threshold. Fixed before looking at any result.


def load_part_c():
    """One row per answer of part C, with its honest confidence."""
    texts = data.load_cord("train")["ground_truth"]
    gts = [data.truth({"ground_truth": t}) for t in texts]
    labs = [data.labels(g) for g in gts]
    images = load_json(CACHE / "phase1" / "images.json")
    groups, _ = data.group_lookalikes([int(x["print"]) for x in images], [data.text_key(g) for g in gts],
                                      [lab["total"] for lab in labs], CFG["split"]["duplicate_max_bits"])
    ids = data.part("C")
    rows = pipeline.table(*pipeline.load_all(ids, "train"), ids, labs, groups)
    return rows, confidence.held_out(rows)


def plain(conf, correct, target):
    return decide.threshold(conf, correct, target)


def careful(conf, correct, target):
    """Geifman and El-Yaniv's rule: accept only as much as we can be 95% sure about."""
    found = decide.guaranteed(conf, correct, target)
    return found["threshold"] if found else None


RULES = {"plain": plain, "careful": careful}


def repeat(conf, correct, receipts, groups, target, rule, size, times=200, seed=0):
    """Choose on `size` random receipts, use on the others, many times. [(coverage, error or None)]"""
    ids = np.unique(receipts)
    group_of = dict(zip(receipts, groups))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(times):
        chosen = rng.permutation(ids)[:size]
        tune = np.isin(receipts, chosen)
        rest = ~np.isin(groups, [group_of[i] for i in chosen])       # look-alikes of the chosen ones are left out
        r = decide.outcome(conf[rest], correct[rest], rule(conf[tune], correct[tune], target))
        out.append((r["coverage"], r["error"]))
    return out


def describe(runs, target):
    """Nothing accepted counts as keeping the target, but it also counts as zero coverage."""
    errors = [e for _, e in runs if e is not None]
    return {"coverage": float(np.mean([c for c, _ in runs])), "error": float(np.mean(errors)) if errors else None,
            "worst": float(np.percentile(errors, 95)) if errors else None,
            "kept": float(np.mean([e is None or e <= target for _, e in runs]))}


def percent(x):
    return "none" if x is None else f"{100 * x:.1f}%"


def main(out):
    rows, conf = load_part_c()
    correct = np.array([r["correct"] for r in rows], bool)
    receipts, groups = np.array([r["id"] for r in rows]), np.array([r["group"] for r in rows])
    saved = load_json(ARTIFACTS / "phase_09_validation.json")["thresholds"]
    result = {"answers": len(rows), "wrong": int((~correct).sum()), "targets": {}}
    print(f"Part C: {len(rows)} answers, {result['wrong']} wrong ({percent(result['wrong'] / len(rows))})")
    for target in TARGETS:
        print(f"\n=== TARGET {percent(target)} ===")
        old = saved[f"method@{target:.2f}"]["threshold"]
        a = decide.outcome(conf, correct, old)
        print(f"Submitted threshold {old:.4f} on these receipts: accepts {percent(a['coverage'])}, error {percent(a['error'])}")
        print("\n  chosen on      rule      accepted   error   bad case   target kept")
        table = {}
        for size in SIZES:
            for name, rule in RULES.items():
                d = table[f"{size} {name}"] = describe(repeat(conf, correct, receipts, groups, target, rule, size), target)
                print(f"  {size:3d} receipts   {name:8s} {percent(d['coverage']):>8s} {percent(d['error']):>7s} {percent(d['worst']):>10s} {percent(d['kept']):>13s}")
        new = {}
        for name, rule in RULES.items():
            t = rule(conf, correct, target)
            new[name] = {"threshold": t, **decide.outcome(conf, correct, t)}
            print(f"\n  From all 600, {name}: threshold {'none' if t is None else f'{t:.4f}'}, accepts {percent(new[name]['coverage'])}", end="")
        print()
        result["targets"][str(target)] = {"submitted": {"threshold": old, **a}, "repeated": table, "new": new}
    save_json(out, result)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiments/threshold/results.json")
