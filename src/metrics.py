"""Our own ranking and calibration metrics. aurc() and at_threshold() stay in official.py.

tests/test_phase3.py checks these against scikit-learn.
"""
import numpy as np

from .official import aurc


def auroc(conf, correct):
    """Chance that a random right answer has a higher confidence than a random wrong one. Ties count half."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    n_right, n_wrong = correct.sum(), (~correct).sum()
    if n_right == 0 or n_wrong == 0:
        return None
    values, group, count = np.unique(conf, return_inverse=True, return_counts=True)
    last_rank = np.cumsum(count)
    rank = (last_rank - (count - 1) / 2)[group]          # tied answers share their average rank
    return float((rank[correct].sum() - n_right * (n_right + 1) / 2) / (n_right * n_wrong))


def brier(conf, correct):
    """Mean squared distance between confidence and the truth (1 right, 0 wrong). Lower is better."""
    return float(np.mean((np.asarray(conf, float) - np.asarray(correct, float)) ** 2))


def reliability(conf, correct, bins=10):
    """For each confidence band: (mean confidence, share right, number of answers)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    band = np.minimum((conf * bins).astype(int), bins - 1)
    return [(float(conf[band == b].mean()), float(correct[band == b].mean()), int((band == b).sum())) for b in np.unique(band)]


def ece(conf, correct, bins=10):
    """Average gap between confidence and share right, weighted by band size. Lower is better."""
    return float(sum(abs(c - r) * n for c, r, n in reliability(conf, correct, bins)) / len(conf))


def risk_curve(conf, correct):
    """(coverage, error among accepted) as we accept more answers, most confident first."""
    order = np.argsort(-np.asarray(conf, float), kind="stable")
    wrong = 1 - np.asarray(correct, float)[order]
    n = np.arange(1, len(wrong) + 1)
    return n / len(wrong), np.cumsum(wrong) / n


def best_coverage(conf, correct, target):
    """Largest share accepted with error at or below target, ties kept together.

    Read off the same answers it is judged on, so it is optimistic. Real thresholds come from validation.
    """
    conf = np.asarray(conf, float)
    cover, risk = risk_curve(conf, correct)
    ordered = np.sort(conf)[::-1]
    ends_tie = np.append(ordered[:-1] != ordered[1:], True)
    ok = ends_tie & (risk <= target)
    return float(cover[ok].max()) if ok.any() else 0.0


def aurc_limits(correct):
    """(perfect ranking, no information). A useful score lies between the two."""
    correct = np.asarray(correct, float)
    return aurc(correct, correct), float(1 - correct.mean())
