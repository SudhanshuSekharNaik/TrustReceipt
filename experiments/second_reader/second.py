"""After the submission: can the two weaknesses seen on receipt 040 be fixed?

1. A second reader from another model family, so that it does not repeat the first reader's mistakes.
2. A suggested correction when the printed evidence supports a different amount.

Nothing here changes the submitted values, model, thresholds or results. Everything is measured on part C of train.
"""
import copy

import numpy as np

from src import confidence, ocr, signals
from src.official import FIELDS, normalise
from src.readings import TYPES, parse_b

# Rule for choosing the reader, fixed before any of them was run: most right amounts on 40 part R receipts,
# among those that give a usable answer on at least 32 of them.
CANDIDATES = {
    "granite": "ibm-granite/granite-vision-4.1-4b",
    "ministral": "mistralai/Ministral-3-3B-Instruct-2512-BF16",
    "gemma": "google/gemma-4-E2B-it",
}
TRIAL, LEAST_USABLE = 40, 32


def clean(text):
    """Other models like code fences and bold marks. Keep only the lines with our three-part form."""
    rows = [r.replace("**", "").replace("`", "").strip() for r in text.splitlines()]
    return "\n".join(r for r in rows if r.count("|") >= 2)


def score_reader(texts, labs):
    """{usable, right}: how many receipts gave a usable answer, and how many of all amounts were right."""
    parsed = [parse_b(clean(t["text"]), t["finished"]) for t in texts]
    right = sum(p["ok"] and normalise(p["values"][f]) == lab[f] for p, lab in zip(parsed, labs) for f in FIELDS)
    return {"usable": sum(p["ok"] for p in parsed), "right": int(right)}


def choose_reader(scores):
    good = {k: s for k, s in scores.items() if s["usable"] >= LEAST_USABLE}
    return max(good, key=lambda k: good[k]["right"]) if good else None


# ---------------------------------------------------------------- fix 1: another reader

def with_reader(raw, text):
    """The same reading A, with reading B replaced."""
    new = copy.copy(raw)
    new["text_b"], new["finished_b"] = clean(text["text"]), text["finished"]
    return new


def add_third(rows, texts_by_id):
    """Keep Qwen's reading B and add the new reader as two more inputs."""
    signals.GROUPS["third"] = ["third_agrees", "third_similarity"]
    for r in rows:
        t = texts_by_id[r["id"]]
        b = parse_b(clean(t["text"]), t["finished"])
        v, other = normalise(r["value"]), normalise(b["values"][r["field"]])
        r["x"] = {**r["x"], "third_agrees": float(v == other) if b["ok"] else np.nan,
                  "third_similarity": signals.similarity(v, other) if b["ok"] else np.nan}
    return rows


def repeats(rows, name="second_agrees"):
    """(wrong answers the reader agreed with, wrong answers it could check). Lower is better."""
    v = np.array([r["x"][name] for r in rows if not r["correct"]], float)
    v = v[~np.isnan(v)]
    return int((v == 1).sum()), len(v)


def doubts(rows, name="second_agrees"):
    """(right answers the reader disagreed with, right answers it could check). Lower is better."""
    v = np.array([r["x"][name] for r in rows if r["correct"]], float)
    v = v[~np.isnan(v)]
    return int((v == 0).sum()), len(v)


# ---------------------------------------------------------------- fix 2: a suggested correction

def suggest(values, words, text_b="", finished_b=False):
    """{field: suggested amount}. Empty when the evidence does not clearly point to one change.

    A suggestion needs two things: the present amounts do not pass a sum, and one change makes that sum work.
    The change is either the only other amount OCR found on that field's own line, or total and cash swapped.
    """
    printed = ocr.amounts(words)
    b = parse_b(text_b, finished_b)
    now = signals.arithmetic(values, printed, b)

    def helped(new, fields):
        after = signals.arithmetic(new, printed, b)
        return all(not now[f][0] and after[f][0] and not after[f][1] for f in fields)

    found = []
    if values["total"] and values["cash"]:
        new = {**values, "total": values["cash"], "cash": values["total"]}
        if helped(new, ("total", "cash")):
            found.append({"total": new["total"], "cash": new["cash"]})
    for f in FIELDS:
        line = {a["n"] for a in printed if f in ocr.fields_named(a["name"])} - {normalise(values[f])}
        if len(line) == 1:
            amount = line.pop()
            if helped({**values, f: amount}, (f,)):
                found.append({f: amount})
    return found[0] if len(found) == 1 else {}          # two possible stories: say nothing
