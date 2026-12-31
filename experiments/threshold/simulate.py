"""Made-up receipts where the true error is known: which rule for the threshold keeps its target?

Real receipts cannot answer this exactly, because the held-out part is small. The mistakes come in two kinds: spread evenly,
or bunched on a few bad receipts. Bunching matters because the careful rule assumes that answers are independent.

    python experiments/threshold/simulate.py
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import numpy as np
from threshold import careful, plain

GRID = np.round(np.arange(0.95, 0, -0.01), 2)          # strictest first


def by_receipt(conf, correct, target, seed=0, delta=0.05):
    """Whole receipts as units. Learn then Test (fixed sequence) with the betting test of Waudby-Smith and Ramdas.

    Excess of a receipt = its accepted mistakes minus the mistakes the target allows. We bet that the average excess is below
    zero. Winning 1 / delta = 20 times the stake is strong evidence. Start strict and loosen until the evidence runs out.
    """
    order = np.random.default_rng(seed).permutation(len(conf) // 5)
    conf, wrong = conf.reshape(-1, 5)[order], ~correct.reshape(-1, 5)[order]
    best = None
    for t in GRID:
        excess = ((conf >= t) * (wrong - target)).sum(1) / 5
        total, squares, money, most = 0.0, target / 5, 0.0, 0.0
        for k, x in enumerate(excess, 1):               # each bet uses only the receipts before it
            mean = total / k
            bet = min(max(-mean / (squares / k + mean**2), 0), 0.75 / (1 - target))
            money += np.log1p(-bet * x)
            most = max(most, money)
            total, squares = total + x, squares + (x - mean) ** 2
        if most < np.log(1 / delta):
            break
        best = float(t)
    return best


def world(n, rng, bunched):
    """n receipts with 5 answers, 6.3% wrong. Many wrong answers still get a high confidence, as in the real data."""
    bad = rng.random(n) < 0.12
    chance = np.where(bad, 0.42, 0.0145) if bunched else np.full(n, 0.063)
    wrong = rng.random((n, 5)) < chance[:, None]
    z = np.where(wrong, rng.normal(2.0, 2.2, (n, 5)), rng.normal(5.0, 1.3, (n, 5)))
    return (1 / (1 + np.exp(-z))).ravel(), ~wrong.ravel()


def main(times=100):
    rng = np.random.default_rng(1)
    rules = {"plain": plain, "careful": careful, "by receipt": by_receipt}
    print("mistakes   target  receipts   " + "   ".join(f"{k + ': kept, accepted':>28s}" for k in rules))
    for bunched in (False, True):
        conf_all, right_all = world(200_000, rng, bunched)
        for target in (0.05, 0.02):
            for n in (200, 600):
                got = {k: [] for k in rules}
                for _ in range(times):
                    conf, right = world(n, rng, bunched)
                    for k, rule in rules.items():
                        t = rule(conf, right, target)
                        use = conf_all >= t if t is not None else np.zeros(len(conf_all), bool)
                        got[k].append(((~right_all[use]).mean() if use.any() else 0.0, use.mean()))
                cells = "   ".join(f"{100 * np.mean([e <= target for e, _ in v]):21.0f}%, {100 * np.mean([c for _, c in v]):4.1f}%" for v in got.values())
                print(f"{'bunched' if bunched else 'even':9s} {100 * target:5.0f}%  {n:8d}   {cells}", flush=True)


if __name__ == "__main__":
    main()
