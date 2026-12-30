"""The brief's code, checked by hand-worked examples and by a fingerprint of its logic."""
import hashlib
import re
from pathlib import Path

import pytest
from PIL import Image

from src.official import at_threshold, aurc, label, normalise, stress

SRC = Path(__file__).resolve().parent.parent / "src" / "official.py"


@pytest.mark.parametrize("raw,out", [
    ("Rp. 111,000", "111000"), ("60.000,00", "60000"), ("", ""), (None, ""), ("0", "0"), (["1,000", "2,000"], "2000"),
    ([], ""), ("-5,000", "5000"), ("1.591.600", "1591600"),
    (0, ""),              # trap: the number 0 becomes blank, so values must stay text
    (60000.0, "600000"),  # trap: a float gains a digit
])
def test_normalise(raw, out):
    assert normalise(raw) == out


def test_label_takes_the_last_block_that_has_the_field():
    assert label({"total": [{"total_price": "1,000"}, {"total_price": "2,000"}, {"cashprice": "5,000"}]}, "total") == "2000"
    assert label({"total": {"total_price": ["1,000", "3,000"]}}, "total") == "3000"
    assert label({}, "tax") == "" and label({"sub_total": None}, "tax") == ""


def test_aurc_by_hand():
    # order: right, wrong, right -> errors so far 0/1, 1/2, 1/3
    assert aurc([.9, .8, .7], [1, 0, 1]) == pytest.approx((0 + 1 / 2 + 1 / 3) / 3)
    assert aurc([.9, .1], [1, 0]) < aurc([.1, .9], [1, 0])


def test_ties_make_aurc_depend_on_row_order():
    assert aurc([1, 1], [1, 0]) != aurc([1, 1], [0, 1])


def test_at_threshold():
    assert at_threshold([.9, .8, .1], [1, 0, 1], .8) == (pytest.approx(2 / 3), .5)
    assert at_threshold([.9, .8], [1, 0], 2.0) == (0.0, 0.0)    # accepts nothing; this 0.0 is not a success


def test_stress_keeps_the_receipt_and_is_repeatable():
    im = Image.effect_noise((200, 300), 60)
    a, b = stress(im), stress(im)
    assert a.size[0] > 200 and a.size[1] > 300 and a.tobytes() == b.tobytes()


def test_official_code_was_not_edited():
    """Fails on any change except spacing and line breaks."""
    text = re.sub(r"\s+", "", SRC.read_text())
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == "62c48af55d0f3364"
