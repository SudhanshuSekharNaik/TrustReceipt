"""Phase 10: freeze everything, then score the test set once. This file is frozen too."""
import csv
import hashlib
import json

import numpy as np

from . import data, readings
from .bootstrap import interval
from .config import ARTIFACTS, ROOT
from .decide import accept, outcome, upper_limit
from .official import aurc, normalise
from .store import environment, load_json, save_json

# Every file that can change a value, a confidence, a threshold or a metric.
CORE = ("config.py", "official.py", "data.py", "decoder.py", "readings.py", "pipeline.py", "audit.py", "ocr.py", "signals.py",
        "baseline.py", "confidence.py", "decide.py", "bootstrap.py", "metrics.py", "final.py")


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- freezing

def code_hashes():
    """{file: hash} of the code and settings, ignoring line-ending differences."""
    paths = [ROOT / "src" / name for name in CORE] + [ROOT / "configs" / "config.yaml"]
    return {p.name: hashlib.sha256(p.read_text().encode()).hexdigest() for p in paths}


def code_mark():
    """Six characters that stand for the code, settings and prompt."""
    return _hash([code_hashes(), readings.run_key()])[:6]


def freeze(model, ablations, validation):
    """Write the manifest that unlocks the test set. A second call only checks that nothing has changed."""
    frozen = {"code": code_hashes(), "reading_run": readings.run_key(), "model": _hash(model), "ablations": _hash(ablations),
              "baseline_kind": validation["baseline_kind"],
              "thresholds": {name: x["threshold"] for name, x in validation["thresholds"].items()}}
    mark = code_mark() + _hash(frozen)[:6]
    if data.FROZEN.exists():
        old = load_json(data.FROZEN)
        if old["mark"] != mark:
            changed = [k for k in frozen if frozen[k] != old["frozen"].get(k)]
            raise RuntimeError(f"Something changed after freezing: {changed}. Stop and tell Claude. Do not delete the manifest.")
        return old
    save_json(data.FROZEN, {"mark": mark, "frozen": frozen, "environment": environment()})
    return load_json(data.FROZEN)


# ---------------------------------------------------------------- scoring

def report(conf, correct, thresholds, draws):
    """Metrics with 95% intervals from the given resamples. thresholds: {target: t or None}."""
    conf, y = np.asarray(conf, float), np.asarray(correct, bool)
    result = {"aurc": aurc(conf, y), "aurc_interval": interval([aurc(conf[d], y[d]) for d in draws]), "targets": {}}
    for target, t in thresholds.items():
        o = outcome(conf, y, t)
        again = [outcome(conf[d], y[d], t) for d in draws]
        errors = [r["error"] for r in again if r["error"] is not None]
        result["targets"][target] = {**o, "threshold": t, "coverage_interval": interval([r["coverage"] for r in again]),
                                     "error_interval": interval(errors) if errors else None,
                                     "limit": upper_limit(o["wrong"], o["accepted"]),
                                     "over_target": float(np.mean([e > float(target) for e in errors])) if errors else None}
    return result


def difference(value, draws):
    """(value on all rows, low, high) for any function of row numbers."""
    everything = np.arange(max(d.max() for d in draws) + 1)
    return (float(value(everything)), *interval([value(d) for d in draws if value(d) is not None]))


def h1(method, base, y, draws):
    """AURC, method minus baseline."""
    return difference(lambda d: aurc(method[d], y[d]) - aurc(base[d], y[d]), draws)


def h2(clean, hard, draws):
    """Rise from clean to stress, method minus baseline. Each argument is (method, baseline, correct) in the same row order."""
    def rise(k, d):
        return aurc(hard[k][d], hard[2][d]) - aurc(clean[k][d], clean[2][d])
    return difference(lambda d: rise(0, d) - rise(1, d), draws)


def h3(full, without, y, has_payment, draws):
    """AURC lost by removing arithmetic: receipts without total, cash and change minus receipts with all three."""
    def loss(d):
        return aurc(without[d], y[d]) - aurc(full[d], y[d])

    def value(d):
        with_all, rest = d[has_payment[d]], d[~has_payment[d]]
        return loss(rest) - loss(with_all) if len(rest) and len(with_all) else None
    return difference(value, draws)


# ---------------------------------------------------------------- the four CSV files

def as_text(value):
    """'Rp. 100.000' -> '100,000'. Always reads back to the same amount."""
    n = normalise(value)
    if not n:
        return ""
    pretty = f"{int(n):,}"
    return pretty if normalise(pretty) == n else n


def write_csv(path, rows, conf, t):
    """receipt_id, field, value, confidence, accepted. Then read it back and compare every row."""
    keep = accept(conf, t)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["receipt_id", "field", "value", "confidence", "accepted"])
        w.writerows([r["id"], r["field"], as_text(r["value"]), repr(float(c)), bool(k)] for r, c, k in zip(rows, conf, keep))
    with open(path, newline="", encoding="utf-8") as f:
        back = list(csv.DictReader(f))
    assert len(back) == len(rows)
    for b, r, c, k in zip(back, rows, conf, keep):
        assert (int(b["receipt_id"]), b["field"]) == (r["id"], r["field"]) and normalise(b["value"]) == normalise(r["value"])
        assert float(b["confidence"]) == float(c) and b["accepted"] == str(bool(k))
    return len(back)


def load_ablations():
    return load_json(ARTIFACTS / "ablation_models.json")
