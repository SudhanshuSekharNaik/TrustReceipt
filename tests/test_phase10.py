import csv
import math

import numpy as np
import pytest

from src import bootstrap, data, final
from src.official import aurc, normalise

VAL = {"baseline_kind": "first", "thresholds": {"method@0.05": {"threshold": .1}}}


def test_freeze_unlocks_once_and_notices_changes(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "FROZEN", tmp_path / "f.json")
    a = final.freeze({"w": [1]}, {}, VAL)
    assert len(a["mark"]) == 12 and a["mark"].startswith(final.code_mark()) and final.freeze({"w": [1]}, {}, VAL) == a
    with pytest.raises(RuntimeError, match="model"):
        final.freeze({"w": [2]}, {}, VAL)
    with pytest.raises(RuntimeError, match="thresholds"):
        final.freeze({"w": [1]}, {}, {**VAL, "thresholds": {"method@0.05": {"threshold": .2}}})


@pytest.mark.parametrize("value,text", [("Rp. 100.000", "100,000"), ("60.000,00", "60,000"), ("0", "0"), ("0000", "0000"), ("", ""),
                                        ("1.0000%", None), ("12", "12"), ("Rp44,545.45", "44,545")])
def test_csv_values_read_back(value, text):
    out = final.as_text(value)
    assert normalise(out) == normalise(value) and (text is None or out == text)


def test_csv_file(tmp_path):
    rows = [{"id": 0, "field": "total", "value": "60.000,00"}, {"id": 0, "field": "tax", "value": ""}]
    assert final.write_csv(tmp_path / "x" / "a.csv", rows, np.array([1 / 3, 0.0]), .3) == 2
    got = list(csv.reader(open(tmp_path / "x" / "a.csv")))
    assert got[0] == ["receipt_id", "field", "value", "confidence", "accepted"]
    assert got[1] == ["0", "total", "60,000", repr(1 / 3), "True"] and got[2][-1] == "False"


def toy(seed=0, n=80):
    r = np.random.default_rng(seed)
    y = r.random(5 * n) < .85
    return y, y + r.normal(0, .4, 5 * n), r.random(5 * n), bootstrap.resamples(np.repeat(np.arange(n), 5), 100)


def test_hypotheses_have_the_right_sign():
    y, good, bad, draws = toy()
    v, low, high = final.h1(good, bad, y, draws)
    assert v == pytest.approx(aurc(good, y) - aurc(bad, y)) and low <= v <= high < 0
    # the method stays good under stress and the baseline turns random: evidence for H2
    assert final.h2((good, good, y), (good, bad, y), draws)[2] < 0
    assert final.h2((good, good, y), (bad, good, y), draws)[1] > 0
    # arithmetic matters only on receipts with all three amounts: evidence for H3
    has = np.repeat(np.arange(80) % 2 == 0, 5)
    assert final.h3(good, np.where(has, bad, good), y, has, draws)[2] < 0


def test_report():
    y, good, _, draws = toy()
    r = final.report(good, y, {"0.05": .5, "0.02": None}, draws)
    a, b = r["targets"]["0.05"], r["targets"]["0.02"]
    assert a["coverage_interval"][0] <= a["coverage"] <= a["coverage_interval"][1] and a["wrong"] <= a["accepted"]
    assert b["accepted"] == 0 and b["error"] is None and b["error_interval"] is None and not math.isnan(r["aurc"])
