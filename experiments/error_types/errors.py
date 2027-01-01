"""Error analysis: what kind of mistake is each wrong answer, and which kinds does the confidence miss?

Train part C only (600 receipts). Validation and test are not used. No label is changed.

Fixed before anything was run:
- The kinds below and the rules in kind(). They follow the 20 test errors that were read by hand. After a review, before
  any run, "other line of the field" was split from the label problems.
- OCR also makes mistakes, so "invented" and "other" only mean that OCR cannot tell.
- Two new checks, one for each kind of reading mistake a machine can notice without the label: named_other (wrong line)
  and one_digit_off (digit misread). They are tested together, once.
- They are kept only if AURC falls and the whole 95% interval of the change is below zero.
"""
import numpy as np

from src import ocr, signals
from src.official import normalise

KINDS = ("wrong line", "other line of the field", "digit misread", "missed", "invented", "possible label problem", "other")


def places(amount, field, printed):
    """Where OCR sees this amount: (on a line of this field, on a line with another name, anywhere)."""
    lines = [a for a in printed if a["n"] == amount]
    own = any(field in ocr.fields_named(a["name"]) for a in lines)
    other = any(field not in ocr.fields_named(a["name"]) and (ocr.fields_named(a["name"]) or ocr.charge_named(a["name"])) for a in lines)
    return own, other, bool(lines)


def one_digit(a, b):
    """48000 and 68000: the same length and one digit different."""
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


def kind(field, said, label, printed):
    """The kind of one wrong answer. Uses the label, so it is for analysis only and never for the score."""
    v = normalise(said)
    if v == label:
        raise ValueError("this answer is right")
    own, other, anywhere = places(v, field, printed) if v else (False, False, False)
    if not v:
        return "missed"
    if own and label and places(label, field, printed)[0]:   # two totals, or a tax rate beside the tax: both are printed for it
        return "other line of the field"
    if label and one_digit(v, label) and not other:          # also when OCR misread it in the same way
        return "digit misread"
    if own:                                             # the receipt prints it as this field, the label says otherwise
        return "possible label problem"
    if anywhere:
        return "wrong line"
    if not label:
        return "invented"
    return "digit misread" if signals.edit_distance(v, label) <= 1 else "other"


# ---------------------------------------------------------------- two new checks, without the label

def new_checks(field, said, words):
    """named_other: the amount is printed, but only beside another name. one_digit_off: this field's line shows almost it.

    NaN means that there was nothing to compare.
    """
    v, printed = normalise(said), ocr.amounts(words)
    own, other, anywhere = places(v, field, printed) if v else (False, False, False)
    line = {a["n"] for a in printed if field in ocr.fields_named(a["name"])}
    return {"named_other": float(other and not own) if anywhere else np.nan,
            "one_digit_off": float(v not in line and any(one_digit(v, n) for n in line)) if v and line else np.nan}


def add_checks(rows, words_by_id):
    signals.GROUPS["new"] = ["named_other", "one_digit_off"]
    for r in rows:
        r["x"] = {**r["x"], **new_checks(r["field"], r["value"], words_by_id[r["id"]])}
    return rows
