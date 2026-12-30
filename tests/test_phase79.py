import numpy as np
import pytest

from src import decide


def test_threshold_rule_by_hand():
    conf = np.array([.9] * 30 + [.5] * 10 + [0.0] * 5)
    y = np.array([True] * 30 + [False] + [True] * 9 + [True] * 5)
    assert decide.threshold(conf, y, .05) == .5                 # (1+1)/(1+40) = 4.9%
    assert decide.threshold(conf, y, .04) == .9                 # (1+0)/(1+30) = 3.2%
    assert decide.threshold(conf, y, .02) is None


def test_zero_is_never_a_threshold_and_nothing_is_not_success():
    assert decide.threshold(np.zeros(100), np.ones(100, bool), .05) is None
    r = decide.outcome(np.ones(5), np.ones(5, bool), None)
    assert r == {"accepted": 0, "wrong": 0, "coverage": 0.0, "error": None}


def test_rule_is_the_lowest_that_qualifies():
    rng = np.random.default_rng(0)
    for _ in range(30):
        c, y = rng.random(200).round(2), rng.random(200) < .93
        ok = [t for t in np.unique(c) if t > 0 and (1 + (~y[c >= t]).sum()) / (1 + (c >= t).sum()) <= .05]
        assert decide.threshold(c, y, .05) == (min(ok) if ok else None)


def test_upper_limit():
    assert decide.upper_limit(0, 100) == pytest.approx(1 - .05 ** .01, abs=1e-9)     # 2.95%, the "rule of three"
    beta = pytest.importorskip("scipy.stats").beta
    for k, n in ((1, 50), (7, 480), (24, 500)):
        assert decide.upper_limit(k, n) == pytest.approx(beta.ppf(.95, k + 1, n - k), abs=1e-7)
    assert decide.upper_limit(3, 3) == 1 and decide.upper_limit(0, 0) == 1
    for errors, least in ((0, 149), (1, 236), (2, 313)):          # the sample sizes quoted in the plan
        assert decide.upper_limit(errors, least) < .02 <= decide.upper_limit(errors, least - 1)


def test_guarantee_is_stricter_than_the_simple_rule():
    rng = np.random.default_rng(1)
    c = rng.random(2000)
    y = rng.random(2000) < .8 + .2 * c
    g = decide.guaranteed(c, y, .05)
    assert g["threshold"] >= decide.threshold(c, y, .05) and g["limit"] <= .05
    assert decide.guaranteed(np.zeros(9), np.ones(9, bool), .05) is None


def test_rehearsal_never_scores_a_receipt_it_tuned_on(monkeypatch):
    receipts = np.repeat(np.arange(60), 5)
    groups = np.where(receipts == 1, 0, receipts)               # receipts 0 and 1 are look-alikes
    seen = []
    monkeypatch.setattr(decide, "threshold", lambda c, y, t: seen.append(set(groups[c.astype(int)])) or 0.5)
    monkeypatch.setattr(decide, "outcome", lambda c, y, t: seen.append(set(groups[c.astype(int)])) or {"coverage": 1, "error": 0})
    decide.rehearse(np.arange(300), np.ones(300), receipts, groups, .05, size=20, times=20)
    assert all(not seen[k] & seen[k + 1] for k in range(0, len(seen), 2))
