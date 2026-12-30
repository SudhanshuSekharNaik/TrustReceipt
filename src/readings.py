"""Reading A (the extracted values) and Reading B (a second look, evidence only)."""
import base64
import hashlib
import re
import time

import numpy as np

from .config import ARTIFACTS, CFG
from .decoder import shrink, value_span_stats
from .official import FIELDS, normalise
from .store import load_json

_BASE = """Read this receipt and fill in five amounts from its payment summary.

subtotal: sum of the items before tax, only if a subtotal line is printed
tax: tax amount (tax, PPN, PB1, pajak), not a service charge
total: final amount to pay
cash: cash handed over by the customer (cash, tunai, bayar), not a card or e-money payment
change: change given back (change, kembali)

Copy each amount exactly as printed, digits and separators. If the receipt does not print
that line, use an empty string. Do not calculate anything.
Answer with JSON only, keys in this order:
{"subtotal": "", "tax": "", "total": "", "cash": "", "change": ""}"""

# On part R the base prompt copied the total into subtotal on 70 receipts that print no subtotal.
_RULE = """Many receipts print no subtotal line. Give a subtotal only if it has its own printed line,
named for example SUBTOTAL, SUB TOTAL or HARGA JUAL. If the items are followed directly by the
total, subtotal is an empty string. Never copy the total into subtotal.

"""


def _add_rule(prompt):
    return prompt.replace("Copy each amount exactly", _RULE + "Copy each amount exactly")


def _total_first(prompt):
    lines = prompt.split("\n")
    total = next(x for x in lines if x.startswith("total:"))
    lines.remove(total)
    lines.insert(next(k for k, x in enumerate(lines) if x.startswith("subtotal:")), total)
    lines[-1] = '{"total": "", "subtotal": "", "tax": "", "cash": "", "change": ""}'
    return "\n".join(lines)


# Simplest first. Phase 2b compares them on part R and saves the winner.
PROMPTS_A = {"base": _BASE, "rule": _add_rule(_BASE), "order": _total_first(_BASE), "both": _add_rule(_total_first(_BASE))}
CHOICE = ARTIFACTS / "prompt_choice.json"


def chosen():
    """Name of the Reading A prompt in use."""
    return load_json(CHOICE)["name"] if CHOICE.exists() else "base"


PROMPT_B = """Go down the part of this receipt below the list of items. For every printed line
that has an amount, write one line in this form:
printed label | printed amount | type
where type is one of: subtotal, tax, service, discount, rounding, total, cash, card, change, other.
Copy labels and amounts exactly as printed. Skip the purchased items. Write nothing else."""

TYPES = {*FIELDS, "service", "discount", "rounding", "card", "other"}
DECIDE = {f: re.compile(rf'"{f}"\s*:\s*$') for f in FIELDS}
_VALUE = r'"{f}"\s*:\s*("(?:[^"\\]|\\.)*"|null|-?[\d.,]*\d)'


def parse_a(text):
    """{field: {read, value, start, end}}. Works on broken or cut-off JSON.

    read=False means the field could not be recovered. A blank the model really wrote is read=True.
    For a blank, the span is the closing quote: the character that settled it.
    """
    out = {}
    for f in FIELDS:
        m = re.search(_VALUE.format(f=f), text)
        if not m:
            out[f] = {"read": False, "value": "", "start": None, "end": None}
            continue
        raw, s, e = m.group(1), m.start(1), m.end(1)
        if raw == '""':
            v, s = "", e - 1
        elif raw.startswith('"'):
            v, s, e = raw[1:-1].strip(), s + 1, e - 1
        else:
            v = "" if raw == "null" else raw
        out[f] = {"read": True, "value": v, "start": s, "end": e}
    return out


def parse_b(text, finished=True):
    """{ok, lines: [{name, amount, type}], values: {field: text}}. ok=False: no evidence, never 'blank'."""
    lines = []
    for row in text.splitlines():
        p = [x.strip() for x in row.strip().strip("|").split("|")]
        if len(p) == 3 and normalise(p[1]) and p[2].lower() in TYPES:
            lines.append({"name": p[0], "amount": p[1], "type": p[2].lower()})
    values = {f: "" for f in FIELDS}
    for x in lines:                                    # the last line of a type wins, as in the brief's label()
        if x["type"] in values:
            values[x["type"]] = x["amount"]
    return {"ok": bool(lines) and finished, "lines": lines, "values": values}


def run_key(cfg=None):
    """Name of the cache folder. Any change to model, prompts or image size starts a new one."""
    cfg = cfg or CFG["extractor"]
    s = repr((sorted(cfg.items(), key=str), PROMPTS_A[chosen()], PROMPT_B))
    return f"{cfg['model'].split('/')[-1]}-{cfg['precision']}-{hashlib.sha256(s.encode()).hexdigest()[:8]}"


def _pack(vectors):
    return base64.b64encode(np.stack(vectors).mean(0).astype(np.float16).tobytes()).decode()


def read_receipt(dec, img, cfg=None):
    """Everything the extractor can tell us about one receipt, ready to save as JSON."""
    cfg = cfg or CFG["extractor"]
    img, t0 = shrink(img, cfg["max_pixels"]), time.time()
    a = dec.run(img, PROMPTS_A[chosen()], cfg["max_new_tokens"]["A"], DECIDE)
    b = dec.run(img, PROMPT_B, cfg["max_new_tokens"]["B"])
    fields = {}
    for f, p in parse_a(a["text"]).items():
        r = fields[f] = {"read": p["read"], "value": p["value"], "token": None, "blank_share": a["blank_share"].get(f)}
        if p["read"]:
            r["token"] = value_span_stats(a["steps"], p["start"], p["end"])
            r["hidden"] = _pack([h.numpy() for h, s in zip(a["hidden"], a["steps"]) if s["start"] < p["end"] and s["end"] > p["start"]])
    return {"fields": fields, "text_a": a["text"], "finished_a": a["finished"],
            "text_b": b["text"], "finished_b": b["finished"], "seconds": round(time.time() - t0, 2)}


def try_prompt(dec, img, name, cfg=None):
    """Reading A only, with a named prompt. Used to compare prompts on part R."""
    cfg = cfg or CFG["extractor"]
    a = dec.run(shrink(img, cfg["max_pixels"]), PROMPTS_A[name], cfg["max_new_tokens"]["A"])
    return {"fields": {f: {"read": p["read"], "value": p["value"]} for f, p in parse_a(a["text"]).items()}, "text_a": a["text"]}


def trial_folder(cache, name, cfg=None):
    """Trials are filed by the exact prompt and settings, so an edited prompt never reuses old answers."""
    key = hashlib.sha256(repr((sorted((cfg or CFG["extractor"]).items(), key=str), PROMPTS_A[name])).encode()).hexdigest()[:8]
    return cache / "prompt_trials" / f"{name}-{key}"


def choose_prompt(correct, margin=5):
    """Fixed rule: most right answers on part R, but take a simpler prompt if it is within `margin` answers."""
    best = max(correct.values())
    return next(name for name in PROMPTS_A if name in correct and correct[name] >= best - margin)


def score(raw, lab):
    """[{field, value, label, correct, kind}] for one receipt."""
    out = []
    for f in FIELDS:
        v, t = raw["fields"][f]["value"], lab[f]
        n = normalise(v)
        kind = "right" if n == t else "not recovered" if not raw["fields"][f]["read"] else \
            "missed" if not n else "invented" if not t else "wrong amount"
        out.append({"field": f, "value": v, "label": t, "correct": n == t, "kind": kind})
    return out


def answers(raws, ids, labs):
    """All answers of many receipts in one list, each with its receipt number."""
    return [{"id": i, **x} for i, raw in zip(ids, raws) for x in score(raw, labs[i])]


def summary(rows):
    """Accuracy overall, on fields present, and the kinds of mistake for each field."""
    lines = [f"Accuracy: all answers {100 * np.mean([r['correct'] for r in rows]):.1f}%, "
             f"fields present {100 * np.mean([r['correct'] for r in rows if r['label']] or [0]):.1f}%"]
    for f in FIELDS:
        mine = [r for r in rows if r["field"] == f]
        kinds = {}
        for r in mine:
            if not r["correct"]:
                kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        lines.append(f"  {f:9s} {100 * np.mean([r['correct'] for r in mine]):5.1f}%  {kinds}")
    return "\n".join(lines)
