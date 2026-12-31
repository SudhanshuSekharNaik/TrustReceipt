import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import numpy as np
from second import choose_reader, clean, doubts, repeats, score_reader, suggest, with_reader


def words(*lines):
    """OCR words for printed lines such as ('TOTAL', '68,000')."""
    out = []
    for k, line in enumerate(lines):
        for j, text in enumerate(line):
            x, y = 20 + 200 * j, 40 * k
            out.append([[[x, y], [x + 100, y], [x + 100, y + 20], [x, y + 20]], text, 0.99])
    return out


def values(**v):
    return {**dict.fromkeys(("subtotal", "tax", "total", "cash", "change"), ""), **v}


SLIP = words(("TOTAL", "68,000"), ("CASH", "100,000"), ("CHANGE", "32,000"))


def test_a_misread_total_gets_the_printed_amount():
    assert suggest(values(total="48,000", cash="100,000", change="32,000"), SLIP) == {"total": "68000"}


def test_amounts_that_add_up_are_left_alone():
    assert suggest(values(total="68,000", cash="100,000", change="32,000"), SLIP) == {}


def test_no_sum_means_no_suggestion():
    assert suggest(values(total="48,000"), SLIP) == {}                       # nothing to add up
    assert suggest(values(total="48,000", cash="100,000", change="32,000"), []) == {}       # no OCR


def test_a_printed_amount_that_does_not_add_up_is_not_suggested():
    slip = words(("TOTAL", "67,000"), ("CASH", "100,000"), ("CHANGE", "32,000"))
    assert suggest(values(total="48,000", cash="100,000", change="32,000"), slip) == {}


def test_swapped_total_and_cash():
    got = suggest(values(total="62,000", cash="61,799", change="201"), [])
    assert got == {"total": "61,799", "cash": "62,000"}


def test_two_possible_stories_give_no_suggestion():
    slip = words(("TOTAL", "68,000"), ("CASH", "80,000"), ("CHANGE", "32,000"))
    assert suggest(values(total="48,000", cash="100,000", change="32,000"), slip) == {}


def test_clean_keeps_only_payment_lines():
    text = "Here you go:\n```\n**TOTAL** | 68,000 | total\n```\nDone"
    assert clean(text) == "TOTAL | 68,000 | total"


def test_choosing_a_reader():
    good = {"text": "TOTAL | 5,000 | total", "finished": True}
    lab = values(total="5000")
    assert score_reader([good, {"text": "sorry", "finished": True}], [lab, lab]) == {"usable": 1, "right": 5}
    scores = {"a": {"usable": 40, "right": 150}, "b": {"usable": 39, "right": 160}, "c": {"usable": 10, "right": 199}}
    assert choose_reader(scores) == "b"
    assert choose_reader({"c": scores["c"]}) is None


def test_only_reading_b_changes():
    raw = {"fields": {"total": 1}, "text_b": "old", "finished_b": False}
    new = with_reader(raw, {"text": "TOTAL | 5 | total", "finished": True})
    assert new["fields"] == raw["fields"] and new["finished_b"] and new["text_b"] == "TOTAL | 5 | total"
    assert raw["text_b"] == "old"


def test_counts_skip_missing_evidence():
    rows = [{"correct": c, "x": {"second_agrees": v}} for c, v in ((False, 1.0), (False, 0.0), (False, np.nan), (True, 0.0), (True, 1.0))]
    assert repeats(rows) == (1, 2) and doubts(rows) == (1, 2)
