"""A small trained step: should this answer be blank?

The error analysis found that in 81 of 190 wrong answers Qwen gave an amount although the label is blank. This step looks at
the evidence for each amount and may change it to blank. It never writes an amount.

Fixed before anything was run:
- It is the same logistic regression as the confidence score, with the inputs in EXTRA added. Its target: the label is blank.
- An amount becomes blank when the chance is at least one half. This limit is not tuned.
- Part C (600 receipts): every decision comes from a model that never saw that receipt or a look-alike.
- Part R (200 receipts): a model from all of part C is used on it once. R was used earlier to choose the prompt, not for this step.
- It is kept only if accuracy rises on part C with the whole 95% interval above zero, and does not fall on part R.
Validation and test are not used. No label is changed.
"""
import numpy as np

from src import confidence, ocr, signals
from src.official import normalise
from src.signals import DESIGN

EXTRA = ["named_line", "named_other", "is_zero", "same_as_other"]
HALF = 0.5


def extra(field, value, words, others):
    """Four facts about one amount, without the label. others: the receipt's other amounts."""
    v, printed = normalise(value), ocr.amounts(words)
    here = [ocr.fields_named(a["name"]) for a in printed if a["n"] == v]
    names = [ocr.fields_named(a["name"]) or ocr.charge_named(a["name"]) for a in printed if a["n"] == v and field not in ocr.fields_named(a["name"])]
    return {"named_line": float(any(field in ocr.fields_named(w[1]) for w in words)) if words else np.nan,       # is this field's name printed?
            "named_other": float(any(names) and not any(field in h for h in here)) if here else np.nan,          # the amount has another name
            "is_zero": float(v == "0"), "same_as_other": float(v in others - {""})}


def prepare(rows, words_by_id):
    signals.GROUPS["extra"] = EXTRA
    values = {}
    for r in rows:
        values.setdefault(r["id"], {})[r["field"]] = normalise(r["value"])
    for r in rows:
        others = {v for f, v in values[r["id"]].items() if f != r["field"]}
        r["x"] = {**r["x"], **extra(r["field"], r["value"], words_by_id[r["id"]], others)}
    return rows


GROUPS = (*DESIGN, "extra")
EVIDENCE = [g for g in DESIGN if g != "context"]


def amounts_only(rows):
    """The answers that are not blank, with a new question: is the label blank?"""
    return [{**r, "correct": r["label"] == ""} for r in rows if normalise(r["value"])]


def decide(rows, chances):
    """New rows. chances: {(receipt, field): chance that it should be blank}. An answer that was already blank has none.

    The evidence of a changed answer was about the old amount, so it is set to missing. What counts for it is how sure the
    decision was: 'sure' is the log-odds of the side that was taken.
    """
    out = []
    for r in rows:
        p = chances.get((r["id"], r["field"]))
        change = p is not None and p >= HALF
        value = "" if change else r["value"]
        side = np.nan if p is None else np.clip(p if change else 1 - p, 1e-6, 1 - 1e-6)
        old = {k: np.nan for k in signals.columns(EVIDENCE)} | {"is_blank": 1.0} if change else {}
        out.append({**r, "value": value, "correct": normalise(value) == r["label"],
                    "x": {**r["x"], **old, "sure": float(np.log(side / (1 - side))), "changed": float(change)}})
    return out


def chances(model, rows):
    asked = amounts_only(rows)
    return {(r["id"], r["field"]): float(p) for r, p in zip(asked, confidence.score(model, asked))} if asked else {}


def chances_held_out(rows):
    asked = amounts_only(rows)
    return {(r["id"], r["field"]): float(p) for r, p in zip(asked, confidence.held_out(asked, GROUPS))}


def learn(rows):
    """(blank model, confidence model) from these rows. The second learns from decisions made on receipts the first had not seen."""
    signals.GROUPS["step"] = ["sure", "changed"]
    after = decide(rows, chances_held_out(rows))
    return confidence.fit(amounts_only(rows), GROUPS), confidence.fit(after, (*DESIGN, "step"))


def use(models, rows):
    """(new rows, their confidences)"""
    after = decide(rows, chances(models[0], rows))
    return after, confidence.score(models[1], after)


def held_out(rows):
    """Both models learned without the receipt they are used on. Look-alikes stay together."""
    fold = confidence.folds(np.array([r["group"] for r in rows]), seed=0)
    after, conf = [None] * len(rows), np.empty(len(rows))
    for k in np.unique(fold):
        inside = np.flatnonzero(fold == k)
        new, c = use(learn([r for r, f in zip(rows, fold) if f != k]), [rows[i] for i in inside])
        conf[inside] = c
        for i, r in zip(inside, new):
            after[i] = r
        print(f"  part {len(np.unique(fold[fold <= k]))} of {len(np.unique(fold))} done", flush=True)
    return after, conf
