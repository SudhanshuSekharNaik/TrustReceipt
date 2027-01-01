import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import numpy as np
import pytest
from errors import KINDS, add_checks, kind, new_checks, one_digit

from src import ocr


def slip(*lines):
    """OCR words for (name, amount) lines."""
    box = lambda x, y: [[x, y], [x + 100, y], [x + 100, y + 20], [x, y + 20]]
    return [w for k, (name, amount) in enumerate(lines) for w in ([box(0, 40 * k), name, .9], [box(300, 40 * k), amount, .9])]


BILL = slip(("SUBTTL", "117,500"), ("SVC CHG 6%", "11,070"), ("PB1 10%", "19,557"), ("TOTAL", "148,127"), ("CASH", "150,000"), ("KEMBALI", "1,873"))


@pytest.mark.parametrize("field, said, label, expected", [             # like the errors that were read by hand
    ("tax", "11,070", "19557", "wrong line"),                           # the service charge
    ("total", "150,000", "", "wrong line"),                             # the cash
    ("change", "1,873", "", "possible label problem"),                  # printed as KEMBALI, but the label is blank
    ("total", "168,127", "148127", "digit misread"),
    ("cash", "", "150000", "missed"),
    ("tax", "777", "", "invented"),
    ("total", "9", "148127", "other"),
])
def test_kind(field, said, label, expected):
    assert kind(field, said, label, ocr.amounts(BILL)) == expected and expected in KINDS


def test_kinds_that_once_looked_like_label_problems():
    two = ocr.amounts(slip(("TOTAL", "110,000"), ("GRAND TOTAL", "121,000")))
    assert kind("total", "110,000", "121000", two) == "other line of the field"
    assert kind("total", "48,000", "68000", ocr.amounts(slip(("TOTAL", "48,000")))) == "digit misread"      # OCR misread it too
    rate = slip(("TAX", "10.000")) + [[[[500, 0], [600, 0], [600, 20], [500, 20]], "3,636", .9]]
    assert kind("tax", "10.000", "3636", ocr.amounts(rate)) == "other line of the field"


def test_a_right_answer_has_no_kind():
    with pytest.raises(ValueError):
        kind("tax", "19,557", "19557", ocr.amounts(BILL))


def test_one_digit():
    assert one_digit("48000", "68000") and not one_digit("48000", "48000") and not one_digit("4800", "48000")


def test_new_checks_without_the_label():
    assert new_checks("tax", "11,070", BILL) == {"named_other": 1.0, "one_digit_off": 0.0}
    assert new_checks("tax", "19,557", BILL) == {"named_other": 0.0, "one_digit_off": 0.0}
    x = new_checks("total", "168,127", BILL)
    assert x["one_digit_off"] == 1.0 and np.isnan(x["named_other"])     # not printed anywhere: nothing to say
    assert all(np.isnan(v) for v in new_checks("total", "", BILL).values()) and all(np.isnan(v) for v in new_checks("total", "5", []).values())


def test_the_label_is_never_an_input():
    row = {"id": 1, "field": "tax", "value": "11,070", "label": "19557", "x": {}}
    a, b = add_checks([dict(row)], {1: BILL})[0]["x"], add_checks([{**row, "label": "11070"}], {1: BILL})[0]["x"]
    assert a == b
