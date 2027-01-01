import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import numpy as np
from blank import EXTRA, amounts_only, decide, extra, held_out, learn, prepare, use

from src.signals import DESIGN, columns


def slip(*lines):
    box = lambda x, y: [[x, y], [x + 100, y], [x + 100, y + 20], [x, y + 20]]
    return [w for k, (name, amount) in enumerate(lines) for w in ([box(0, 40 * k), name, .9], [box(300, 40 * k), amount, .9])]


BILL = slip(("NOODLES", "50,000"), ("TOTAL", "50,000"), ("CASH", "100,000"))


def test_the_four_facts():
    assert extra("tax", "0", BILL, {"50000"}) == {"named_line": 0.0, "named_other": extra("tax", "0", BILL, set())["named_other"], "is_zero": 1.0, "same_as_other": 0.0}
    x = extra("subtotal", "50,000", BILL, {"50000", ""})
    assert x == {"named_line": 0.0, "named_other": 1.0, "is_zero": 0.0, "same_as_other": 1.0}       # a copied total
    assert extra("total", "50,000", BILL, {""}) == {"named_line": 1.0, "named_other": 0.0, "is_zero": 0.0, "same_as_other": 0.0}
    assert np.isnan(extra("total", "5", [], set())["named_line"])


def row(i, field="tax", value="0", label="", **x):
    return {"id": i, "group": i, "field": field, "value": value, "label": label, "correct": (value.replace(",", "") == label),
            "x": {**dict.fromkeys(columns(DESIGN), 0.0), **dict.fromkeys(EXTRA, 0.0), "unread": False, "no_check": False, **x}}


def test_it_only_ever_makes_an_amount_blank():
    rows = [row(1), row(2, value="5,000", label="5000"), row(3, value="", label="7000")]
    new = decide(rows, {(1, "tax"): 0.5, (2, "tax"): 0.49})
    assert [r["value"] for r in new] == ["", "5,000", ""] and [r["correct"] for r in new] == [True, True, False]
    assert np.isnan(new[0]["x"]["ocr_support"]) and new[0]["x"]["is_blank"] == 1 and new[1]["x"]["ocr_support"] == 0     # old evidence is dropped
    assert new[0]["x"]["sure"] == 0 and new[1]["x"]["sure"] > 0 and np.isnan(new[2]["x"]["sure"])
    assert rows[0]["value"] == "0" and len(amounts_only(rows)) == 2                                  # the input is not changed


def made_up(n=240, seed=0):
    """A zero without its printed name is wrong, any other amount is right, with some noise."""
    rng, rows = np.random.default_rng(seed), []
    prepare([], {})                                                                                   # names the extra inputs
    for i in range(n):
        zero = rng.random() < 0.4
        label = "" if zero and rng.random() < 0.95 else "0" if zero else "5000"
        rows.append(row(i, value="0" if zero else "5,000", label=label, is_zero=float(zero), named_line=float(not zero)))
    return rows


def test_it_learns_when_to_leave_a_field_empty():
    rows = made_up()
    after, conf = held_out(rows)
    assert np.mean([r["correct"] for r in after]) > np.mean([r["correct"] for r in rows]) + 0.25
    assert len(conf) == len(rows) and [r["id"] for r in after] == [r["id"] for r in rows]


def test_labels_of_the_receipts_being_read_are_not_used():
    models, fresh = learn(made_up()), made_up(30, seed=5)
    lied = [{**r, "label": "123", "correct": False} for r in fresh]
    a, b = use(models, fresh), use(models, lied)
    assert [r["value"] for r in a[0]] == [r["value"] for r in b[0]] and np.array_equal(a[1], b[1])
