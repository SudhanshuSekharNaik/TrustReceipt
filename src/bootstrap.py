"""Uncertainty by resampling whole receipts. Look-alike receipts are one unit."""
import numpy as np

from .official import aurc


def resamples(groups, times=1000, seed=0):
    """Row numbers for each resample. Reuse the same list for every score, so comparisons are paired."""
    groups = np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for _ in range(times)]


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def compare_aurc(new, old, correct, draws):
    """(difference, low, high). Below zero means the new score ranks better."""
    new, old, y = np.asarray(new), np.asarray(old), np.asarray(correct)
    diffs = [aurc(new[d], y[d]) - aurc(old[d], y[d]) for d in draws]
    return aurc(new, y) - aurc(old, y), *interval(diffs)


def verdict(low, high):
    return "better" if high < 0 else "worse" if low > 0 else "inconclusive"
