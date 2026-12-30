"""Phase 3: the simplest confidence the model itself gives, three ways.

first: probability of the token that starts the value
mean:  geometric mean over the value's tokens
min:   the weakest token
A blank value has one deciding token, so all three agree on it. A field that could not be read scores 0.
"""
import math

KINDS = ("first", "mean", "min")


def scores(field):
    """{kind: probability} for one field of a saved reading."""
    if not field["read"] or field["token"] is None:
        return dict.fromkeys(KINDS, 0.0)
    return {kind: math.exp(field["token"][f"lp_{kind}"]) for kind in KINDS}


def add(rows, raws, ids):
    """Attach the three scores to every answer."""
    by_id = dict(zip(ids, raws))
    for r in rows:
        r.update(scores(by_id[r["id"]]["fields"][r["field"]]))
    return rows
