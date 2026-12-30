"""Phase 7: turn a confidence into accept or reject, and say how sure we are about the error rate."""
import math

import numpy as np


def threshold(conf, correct, target):
    """Lowest confidence above zero where (1 + wrong) / (1 + accepted) <= target. None: nothing qualifies.

    The extra 1 is one imagined mistake. It stops a handful of lucky answers from looking perfect.
    """
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    for t in np.unique(conf[conf > 0]):                        # lowest first, so the first hit accepts the most
        keep = conf >= t
        if (1 + (~correct[keep]).sum()) / (1 + keep.sum()) <= target:
            return float(t)
    return None


def accept(conf, t):
    conf = np.asarray(conf, float)
    return np.zeros(len(conf), bool) if t is None else conf >= t


def outcome(conf, correct, t):
    """{accepted, wrong, coverage, error}. error is None when nothing was accepted, because 0% would look like success."""
    keep = accept(conf, t)
    wrong = int((~np.asarray(correct, bool)[keep]).sum())
    n = int(keep.sum())
    return {"accepted": n, "wrong": wrong, "coverage": n / len(keep), "error": wrong / n if n else None}


def at_most(k, n, p):
    """Chance of k or fewer mistakes in n independent answers that are each wrong with probability p."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return float(k >= n)
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)
            for i in range(k + 1)]
    top = max(logs)
    return min(1.0, math.exp(top) * sum(math.exp(x - top) for x in logs))


def upper_limit(k, n, delta=0.05):
    """Largest error rate still believable (1 - delta) after k mistakes in n answers. Assumes independent answers."""
    if n == 0 or k >= n:
        return 1.0
    low, high = k / n, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if at_most(k, n, middle) > delta else (low, middle)
    return high


def guaranteed(conf, correct, target, delta=0.05):
    """Geifman and El-Yaniv's selection with a guarantee: {threshold, coverage, limit} or None.

    A binary search over coverage. Every step uses delta / steps, because looking many times makes luck more likely.
    """
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    values = np.unique(conf[conf > 0])
    if not len(values):
        return None
    steps = max(1, math.ceil(math.log2(len(values) + 1)))
    low, high, best = 0, len(values) - 1, None
    while low <= high:
        middle = (low + high) // 2
        r = outcome(conf, correct, values[middle])
        limit = upper_limit(r["wrong"], r["accepted"], delta / steps)
        if limit <= target:
            best = {"threshold": float(values[middle]), "coverage": r["coverage"], "limit": limit}
            high = middle - 1
        else:
            low = middle + 1
    return best


def rehearse(conf, correct, receipts, groups, target, size=100, times=500, seed=0):
    """Choose a threshold on `size` random receipts, use it on the others, many times. [(coverage, error or None)]."""
    conf, correct, receipts, groups = np.asarray(conf), np.asarray(correct, bool), np.asarray(receipts), np.asarray(groups)
    ids = np.unique(receipts)
    group_of = dict(zip(receipts, groups))
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(times):
        chosen = rng.permutation(ids)[:size]
        tune = np.isin(receipts, chosen)
        rest = ~np.isin(groups, [group_of[i] for i in chosen])        # look-alikes of chosen receipts are left out
        r = outcome(conf[rest], correct[rest], threshold(conf[tune], correct[tune], target))
        result.append((r["coverage"], r["error"]))
    return result
