import math

import numpy as np
import pytest

from src import baseline, metrics, readings
from src.official import FIELDS


def data(seed=0, n=400):
    r = np.random.default_rng(seed)
    conf = r.random(n).round(2)                                # rounding creates many ties
    return conf, r.random(n) < 0.3 + 0.6 * conf


@pytest.mark.parametrize("seed", range(3))
def test_metrics_match_scikit_learn(seed):
    m = pytest.importorskip("sklearn.metrics")
    conf, y = data(seed)
    assert metrics.auroc(conf, y) == pytest.approx(m.roc_auc_score(y, conf))
    assert metrics.brier(conf, y) == pytest.approx(m.brier_score_loss(y, conf))


def test_auroc_edges():
    assert metrics.auroc([.1, .9], [0, 1]) == 1 and metrics.auroc([.5, .5], [0, 1]) == .5
    assert metrics.auroc([.5, .6], [1, 1]) is None


def test_ece_by_hand():
    # band 0.9-1.0: confidence 0.95, half right -> gap 0.45; band 0.0-0.1: 0.05, none right -> gap 0.05
    assert metrics.ece([.95, .95, .05, .05], [1, 0, 0, 0]) == pytest.approx((.45 + .05) / 2)


def test_curve_and_coverage():
    cover, risk = metrics.risk_curve([.9, .8, .7, .6], [1, 1, 0, 1])
    assert list(cover) == [.25, .5, .75, 1] and risk == pytest.approx([0, 0, 1 / 3, 1 / 4])
    assert metrics.best_coverage([.9, .8, .7, .6], [1, 1, 0, 1], .05) == .5
    assert metrics.best_coverage([.9, .9], [1, 0], .05) == 0             # tied answers go together
    low, high = metrics.aurc_limits([1, 1, 0, 1])
    assert 0 < low < high == .25


def test_baseline_scores():
    t = {"lp_first": math.log(.5), "lp_mean": math.log(.8), "lp_min": math.log(.4)}
    assert baseline.scores({"read": True, "token": t}) == pytest.approx({"first": .5, "mean": .8, "min": .4})
    assert baseline.scores({"read": False, "token": None}) == {"first": 0, "mean": 0, "min": 0}


def test_prompts_and_choice(tmp_path, monkeypatch):
    p = readings.PROMPTS_A
    assert len(set(p.values())) == 4 and "Never copy the total" in p["both"] and "Never copy" not in p["order"]
    for name in ("order", "both"):
        assert p[name].index("\ntotal:") < p[name].index("\nsubtotal:") and p[name].rstrip().split("{")[-1].startswith('"total"')
    assert all(readings.parse_a(x.split("\n")[-1])[f]["read"] for x in p.values() for f in FIELDS)
    assert readings.choose_prompt({"base": 894, "rule": 960, "order": 930, "both": 963}) == "rule"      # within 5: simpler wins
    assert readings.choose_prompt({"base": 894, "rule": 940, "order": 930, "both": 963}) == "both"
    monkeypatch.setattr(readings, "CHOICE", tmp_path / "none.json")      # start as if no prompt was chosen yet
    before = readings.run_key()
    (tmp_path / "c.json").write_text('{"name": "both"}')
    monkeypatch.setattr(readings, "CHOICE", tmp_path / "c.json")
    assert readings.chosen() == "both" and readings.run_key() != before


def test_parallel_runner_reports_failures(tmp_path, monkeypatch, capsys):
    from src import gpus
    (tmp_path / "ok.py").write_text("import sys; print(sys.argv[1:])")
    (tmp_path / "bad.py").write_text("raise SystemExit('memory is full')")
    monkeypatch.chdir(tmp_path)
    gpus.run_on_all("ok.py", ["--part", "R"], 2, tmp_path / "logs", lambda: "x", every=0.05)
    assert "'--shard', '1', '--of', '2'" in (tmp_path / "logs/ok_1.log").read_text()
    with pytest.raises(RuntimeError):
        gpus.run_on_all("bad.py", [], 1, tmp_path / "logs", lambda: "x", every=0.05)
    assert "memory is full" in capsys.readouterr().out
