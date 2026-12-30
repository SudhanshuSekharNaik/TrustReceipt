"""The main results table, from the four CSV files and the published labels."""
import csv

import numpy as np

from . import bootstrap, final
from .config import CFG
from .official import normalise


def read_predictions(path):
    """{(receipt, field): (value, confidence)}"""
    with open(path, newline="", encoding="utf-8") as f:
        return {(int(r["receipt_id"]), r["field"]): (r["value"], float(r["confidence"])) for r in csv.DictReader(f)}


def build(folder, labs, groups, thresholds):
    """Markdown lines. thresholds: {'method@0.05': number or None, ...}."""
    from .official import FIELDS
    order = [(i, f) for i in range(len(labs)) for f in FIELDS]
    draws = bootstrap.resamples([groups[i] for i, _ in order], CFG["bootstrap_samples"], CFG["seed"])
    lines = ["| Set | Score | Accuracy, all | Accuracy, present | AURC (95%) | Target | Coverage (95%) | Achieved error (95%) | Wrong / accepted |",
             "|---|---|---|---|---|---|---|---|---|"]

    def pct(x):
        return f"{100 * x:.1f}%"

    def span(x):
        return f"{100 * x[0]:.1f} to {100 * x[1]:.1f}"
    for name in ("clean", "stress"):
        for who in ("baseline", "method"):
            p = read_predictions(folder / f"{who}_{name}.csv")
            y = np.array([normalise(p[k][0]) == labs[k[0]][k[1]] for k in order])
            present = np.array([bool(labs[i][f]) for i, f in order])
            r = final.report(np.array([p[k][1] for k in order]), y, {str(t): thresholds[f"{who}@{t}"] for t in CFG["targets"]}, draws)
            for t, o in r["targets"].items():
                error = "undefined, nothing accepted" if o["error"] is None else f"{pct(o['error'])} ({span(o['error_interval'])})"
                lines.append(f"| {name} | {who} | {pct(y.mean())} | {pct(y[present].mean())} | {r['aurc']:.4f} ({r['aurc_interval'][0]:.4f} to {r['aurc_interval'][1]:.4f}) | "
                             f"{float(t):.0%} | {pct(o['coverage'])} ({span(o['coverage_interval'])}) | {error} | {o['wrong']} / {o['accepted']} |")
    return lines
