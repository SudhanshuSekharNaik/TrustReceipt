import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import numpy as np
from threshold import careful, describe, plain, repeat


def made_up(n=300, seed=0):
    """Receipts with 5 answers. Low confidence really does mean more mistakes."""
    rng = np.random.default_rng(seed)
    conf = rng.random(5 * n)
    correct = rng.random(5 * n) < 0.7 + 0.3 * conf
    ids = np.repeat(np.arange(n), 5)
    return conf, correct, ids


def test_careful_never_accepts_more_than_plain():
    conf, correct, _ = made_up()
    a, b = plain(conf, correct, 0.05), careful(conf, correct, 0.05)
    assert b is None or b >= a


def test_lookalikes_of_chosen_receipts_are_left_out():
    conf, correct, ids = made_up(20)
    seen = []

    def rule(c, y, target):
        seen.append(len(c))
        return 0.0
    assert all(c == 1.0 for c, _ in repeat(conf, correct, ids, ids, 0.05, rule, 10, times=3))
    assert seen == [50, 50, 50]
    pairs = ids // 2                                     # receipts 0 and 1 are look-alikes, 2 and 3, and so on
    groups_left = 20 // 2 - len(np.unique(np.random.default_rng(0).permutation(20)[:5] // 2))
    left = []
    import threshold
    real = threshold.decide.outcome
    threshold.decide.outcome = lambda c, y, t: left.append(len(c)) or real(c, y, t)
    try:
        repeat(conf, correct, ids, pairs, 0.05, rule, 5, times=1)
    finally:
        threshold.decide.outcome = real
    assert left == [groups_left * 10]


def test_describe_counts_nothing_accepted_as_zero_coverage():
    d = describe([(0.0, None), (1.0, 0.04), (1.0, 0.10)], 0.05)
    assert abs(d["coverage"] - 2 / 3) < 1e-9 and abs(d["error"] - 0.07) < 1e-9 and abs(d["kept"] - 2 / 3) < 1e-9


def test_same_seed_same_answer():
    conf, correct, ids = made_up()
    a = repeat(conf, correct, ids, ids, 0.1, plain, 100, times=5)
    assert a == repeat(conf, correct, ids, ids, 0.1, plain, 100, times=5)
