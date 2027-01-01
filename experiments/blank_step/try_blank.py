"""Does the blank step help? Part C with cross-validation, then part R once. No GPU."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/threshold"), str(Path(__file__).resolve().parent)]

import numpy as np
from blank import held_out, learn, prepare, use
from threshold import careful, describe, repeat

from src import bootstrap, confidence, data, pipeline
from src.config import CACHE, CFG
from src.official import FIELDS, aurc, normalise
from src.store import load_json, save_json


def load():
    """{part: rows}, with one numbering of look-alikes for both parts."""
    texts = data.load_cord("train")["ground_truth"]
    gts = [data.truth({"ground_truth": t}) for t in texts]
    labs = [data.labels(g) for g in gts]
    images = load_json(CACHE / "phase1" / "images.json")
    groups, _ = data.group_lookalikes([int(x["print"]) for x in images], [data.text_key(g) for g in gts],
                                      [lab["total"] for lab in labs], CFG["split"]["duplicate_max_bits"])
    parts = {}
    for part in ("C", "R"):
        ids = data.part(part)
        raws, looks = pipeline.load_all(ids, "train")
        parts[part] = prepare(pipeline.table(raws, looks, ids, labs, groups), {i: look["words"] for i, look in zip(ids, looks)})
    seen = {r["group"] for r in parts["C"]}
    parts["R"] = [r for r in parts["R"] if r["group"] not in seen]                  # no look-alikes of the training receipts
    return parts


def compare(title, rows, conf, after, new):
    """Print accuracy and ranking before and after. Every resample draws whole look-alike groups."""
    y, z = np.array([r["correct"] for r in rows], float), np.array([r["correct"] for r in after], float)
    draws = bootstrap.resamples([r["group"] for r in rows])
    changed = [(a, b) for a, b in zip(rows, after) if a["value"] != b["value"]]
    fixed, broken = sum(b["correct"] and not a["correct"] for a, b in changed), sum(a["correct"] and not b["correct"] for a, b in changed)
    acc = bootstrap.interval([z[d].mean() - y[d].mean() for d in draws])
    rank = bootstrap.interval([aurc(new[d], z[d]) - aurc(conf[d], y[d]) for d in draws])
    print(f"\n{title}\n  {len(changed)} amounts changed to blank: fixed {fixed}, broken {broken}, still wrong {len(changed) - fixed - broken}")
    print(f"  accuracy {100 * y.mean():.1f}% -> {100 * z.mean():.1f}%, change {100 * (z.mean() - y.mean()):+.2f} points [{100 * acc[0]:+.2f}, {100 * acc[1]:+.2f}]")
    print(f"  AURC     {aurc(conf, y):.4f} -> {aurc(new, z):.4f}, change {aurc(new, z) - aurc(conf, y):+.5f} [{rank[0]:+.5f}, {rank[1]:+.5f}]")
    print("  by field: " + ", ".join(f"{f} {sum(b['correct'] and not a['correct'] for a, b in changed if a['field'] == f)} fixed / "
                                    f"{sum(a['correct'] and not b['correct'] for a, b in changed if a['field'] == f)} broken" for f in FIELDS))
    return {"changed": len(changed), "fixed": fixed, "broken": broken, "accuracy": [y.mean(), z.mean()], "accuracy_interval": list(acc),
            "aurc": [aurc(conf, y), aurc(new, z)], "aurc_interval": list(rank),
            "changes": [[a["id"], a["field"], normalise(a["value"]), a["label"]] for a, _ in changed]}


def main(out):
    parts, result = load(), {}
    C, R = parts["C"], parts["R"]
    print(f"Part C: {len(C)} answers, {sum(not r['correct'] for r in C)} wrong (it should say 190)\nLearning, a few minutes:")
    conf = confidence.held_out(C)
    after, new = held_out(C)
    result["C"] = compare("PART C, receipts the step had not seen", C, conf, after, new)

    print("\nTARGETS on part C (careful threshold chosen on 400 receipts, used on the others, 200 tries)")
    ids, groups = np.array([r["id"] for r in C]), np.array([r["group"] for r in C])
    for title, rows, score in (("before", C, conf), ("after", after, new)):
        ok = np.array([r["correct"] for r in rows], bool)
        for target in (0.05, 0.02):
            tries = repeat(score, ok, ids, groups, target, careful, 400)
            d = result[f"{title} {target}"] = describe(tries, target)
            error = "none" if d["error"] is None else f"{100 * d['error']:.1f}%"
            print(f"  {title:6s} target {100 * target:.0f}%: accepts {100 * d['coverage']:5.1f}%, error {error:>5s}, kept in {100 * d['kept']:.0f}% of tries, "
                  f"nothing accepted in {100 * np.mean([c == 0 for c, _ in tries]):.0f}%")

    base = confidence.score(confidence.fit(C), R)
    after_r, new_r = use(learn(C), R)
    result["R"] = compare(f"PART R, once: {len(R) // 5} other receipts", R, base, after_r, new_r)
    keep = result["C"]["accuracy_interval"][0] > 0 and result["R"]["accuracy"][1] >= result["R"]["accuracy"][0]
    result["keep"] = bool(keep)
    print("\nDECISION:", "KEEP" if keep else "not shown to help")
    save_json(out, result)


if __name__ == "__main__":
    main(sys.argv[1])
