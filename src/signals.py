"""Phase 5: the inputs of the confidence score. Labels are never used here.

14 signals in four groups, plus 5 context inputs. NaN means 'no evidence', never 'agreement'.
"""
import math

import numpy as np

from .ocr import CHARGES, amounts, charge_named, fields_named
from .official import FIELDS, normalise
from .readings import parse_b

GROUPS = {
    "token": ["tok_first", "tok_mean", "tok_min", "tok_margin", "tok_rival"],
    "ocr": ["ocr_support", "ocr_similarity", "ocr_quality", "ocr_right_line", "ocr_conflict"],
    "second": ["second_agrees", "second_similarity"],
    "arithmetic": ["sum_holds", "sum_fails"],
    "context": ["is_blank", "is_subtotal", "is_tax", "is_cash", "is_change"],      # total is the reference
    # tried in ablations only
    "printed": ["ocr_printed"],
    "copy": ["same_as_other"],
    "quality": ["sharpness", "contrast", "tilt"],
}
DESIGN = ("token", "ocr", "second", "arithmetic", "context")
LEFTOVER = 5            # rupiah a bill may miss by: unprinted rounding, measured in Phase 2


def edit_distance(a, b):
    """Fewest single-character insertions, deletions and replacements that turn a into b."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ca != cb))
    return row[-1]


def similarity(a, b):
    """1 for equal texts, 0 for nothing in common."""
    longest = max(len(a), len(b))
    return 1 - edit_distance(a, b) / longest if longest else 1.0


# ---------------------------------------------------------------- token group

def doubt(log_probability):
    """log10 of the chance of being wrong. 0.99 -> -2, 0.9999 -> -4, so near-certainties stay apart."""
    return math.log10(max(-math.expm1(min(log_probability, 0.0)), 1e-9))


def token_signals(field):
    t = field["token"]
    if t is None:
        return dict.fromkeys(GROUPS["token"], math.nan)
    share = field["blank_share"]
    rival = math.nan
    if share is not None:
        rival = 1 - share if not normalise(field["value"]) else share      # the side the model did not take
        rival = math.log10(max(rival, 1e-9))
    return {"tok_first": doubt(t["lp_first"]), "tok_mean": doubt(t["lp_mean"]), "tok_min": doubt(t["lp_min"]),
            "tok_margin": math.log10(max(t["lp_margin"], 1e-3)), "tok_rival": rival}


# ---------------------------------------------------------------- OCR group

def ocr_signals(field, value, printed, words):
    names = GROUPS["ocr"] + GROUPS["printed"]
    if not words:
        return dict.fromkeys(names, math.nan)
    v = normalise(value)
    s = dict.fromkeys(names, 0.0)
    on_line = {a["n"] for a in printed if field in fields_named(a["name"])}
    s["ocr_right_line"] = float(bool(v) and v in on_line)
    s["ocr_conflict"] = float(bool(on_line) and v not in on_line)          # also: we said blank, the line has an amount
    if v and printed:
        same = [a for a in printed if a["n"] == v]
        closest = max(printed, key=lambda a: (similarity(v, a["n"]), a["score"]))
        s["ocr_support"] = 1 / len(same) if same else 0.0
        s["ocr_printed"] = float(bool(same))
        s["ocr_similarity"] = similarity(v, closest["n"])
        s["ocr_quality"] = closest["score"]
    return s


# ---------------------------------------------------------------- arithmetic group

def charges(printed, b):
    """{(kind, amount)} named as service, discount or rounding, by OCR or by Reading B."""
    found = {(kind, int(a["n"])) for a in printed if (kind := charge_named(a["name"])) and not fields_named(a["name"])}
    if b["ok"]:
        found |= {(line["type"], int(normalise(line["amount"]))) for line in b["lines"] if line["type"] in CHARGES}
    return {(kind, amount) for kind, amount in found if amount}


def reachable(found, most=6):
    """Every gap that some of the charges can explain."""
    sums = {0}
    for kind, amount in sorted(found)[:most]:
        sums |= {s + sign * amount for s in sums for sign in CHARGES[kind][1]}
    return sums


def arithmetic(values, printed, b):
    """{field: (holds, fails)} from two sums. Total takes part in both, so it can have one of each."""
    a = {f: int(n) if (n := normalise(v)) else None for f, v in values.items()}
    holds, fails = set(), set()

    def record(fields, ok):
        (holds if ok else fails).update(fields)

    if None not in (a["cash"], a["total"], a["change"]):
        record(("cash", "total", "change"), abs(a["cash"] - a["total"] - a["change"]) <= LEFTOVER)

    # Equal subtotal and total prove nothing: that is exactly what a copied total looks like.
    if None not in (a["subtotal"], a["total"]) and a["subtotal"] != a["total"]:
        gap = a["total"] - a["subtotal"] - (a["tax"] or 0)
        fields = ("subtotal", "total") + (("tax",) if a["tax"] is not None else ())
        if any(abs(gap - s) <= LEFTOVER for s in reachable(charges(printed, b))):
            record(fields, True)
        elif abs(gap) not in {int(p["n"]) for p in printed} - {x for x in a.values() if x is not None}:
            record(fields, False)          # otherwise the gap is printed under a name we cannot read: no verdict
    return {f: (float(f in holds), float(f in fails)) for f in values}


# ---------------------------------------------------------------- everything together

def features(raw, words, picture=None):
    """{field: {input: number, 'unread': bool, 'no_check': bool}} for one receipt."""
    values = {f: raw["fields"][f]["value"] for f in FIELDS}
    plain = {f: normalise(v) for f, v in values.items()}
    b = parse_b(raw["text_b"], raw["finished_b"])
    printed = amounts(words)
    sums = arithmetic(values, printed, b)
    result = {}
    for f in FIELDS:
        v, other = plain[f], normalise(b["values"][f])
        x = {**token_signals(raw["fields"][f]), **ocr_signals(f, v, printed, words)}
        x["second_agrees"] = float(v == other) if b["ok"] else math.nan
        x["second_similarity"] = similarity(v, other) if b["ok"] else math.nan
        x["sum_holds"], x["sum_fails"] = sums[f]
        x["is_blank"] = float(not v)
        for g in ("subtotal", "tax", "cash", "change"):
            x[f"is_{g}"] = float(f == g)
        x["same_as_other"] = float(bool(v) and v in {plain[g] for g in FIELDS if g != f})
        for name in GROUPS["quality"]:
            x[name] = (picture or {}).get(name, math.nan)
        x["unread"] = not raw["fields"][f]["read"]
        x["no_check"] = not b["ok"] and not words          # neither Reading B nor OCR: goes to a person
        result[f] = x
    return result


def columns(groups):
    return [name for g in groups for name in GROUPS[g]]


def matrix(rows, groups):
    return np.array([[r["x"][c] for c in columns(groups)] for r in rows], float)
