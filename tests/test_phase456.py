import math

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from src import bootstrap, confidence, ocr, signals
from src.official import FIELDS, stress


# ---------- Phase 4 ----------
@pytest.mark.parametrize("name,fields", [
    ("SUB. TOTAL", {"subtotal"}), ("SUBTTL", {"subtotal"}), ("HARGA JUAL", {"subtotal"}), ("GRAND TOTAL", {"total"}), ("***TOTAL", {"total"}),
    ("TOTAL.", {"total"}), ("PB1 10%", {"tax"}), ("P.REST", {"tax"}), ("PPN=", {"tax"}), ("RESTAURANT TAX", {"tax"}), ("CASH IDR", {"cash"}),
    ("TUNAI", {"cash"}), ("Tendered:", {"cash"}), ("KEMBALIAN", {"change"}), ("<EMBALI", {"change"}), ("CHANGE DUE", {"change"}),
    ("PAY CASH CHANGE :", {"cash", "change"}), ("DASAR PENGENAAN PAJAK", {"subtotal"}),
    ("TOTAL BAYAR", set()), ("CASHIER BUDI", set()), ("TOTAL ITEM", set()), ("NASI GORENG", set())])
def test_names_from_part_r(name, fields):
    assert ocr.fields_named(name) == fields


@pytest.mark.parametrize("text,found", [("TOTAL45,000", ["45000"]), ("Rp51.000", ["51000"]), ("PB1", []), ("PB1 10% 5,250", ["5250"]),
                                        ("-45", ["45"]), ("0", ["0"]), ("1,591,600", ["1591600"]), ("10%", []), ("Rp. 60.000,00", ["60000"])])
def test_numbers_inside_ocr_text(text, found):
    box = [[0, 0], [90, 0], [90, 20], [0, 20]]
    assert [a["n"] for a in ocr.amounts([[box, text, .9]])] == found


def test_charge_names():
    assert [ocr.charge_named(n) for n in ("SVC CHG 6%", "Disc.", "Pembulatan", "TOTAL")] == ["service", "discount", "rounding", None]


def page(lines, w=700):
    img = Image.new("RGB", (w, 60 * len(lines) + 90), "white")
    d, font = ImageDraw.Draw(img), ImageFont.load_default(30)
    for i, (a, b) in enumerate(lines):
        d.text((40, 45 + 60 * i), a, fill="black", font=font)
        d.text((w - 40, 45 + 60 * i), b, fill="black", font=font, anchor="ra")
    return img


LINES = [("NASI GORENG", "40,000"), ("ES TEH", "10,000"), ("SUBTOTAL", "50,000"), ("SERVICE", "2,500"), ("PB1 10%", "5,250"),
         ("TOTAL", "57,750"), ("CASH", "100,000"), ("CHANGE", "42,250")]
TRUE = dict(subtotal="50,000", tax="5,250", total="57,750", cash="100,000", change="42,250")


@pytest.mark.parametrize("damaged", [False, True])
def test_real_ocr_finds_the_right_lines_even_on_a_bad_photo(damaged):
    pytest.importorskip("rapidocr")
    img = page(LINES)
    found = ocr.amounts(ocr.run_ocr(stress(img) if damaged else img))
    for f, v in TRUE.items():
        assert any(a["n"] == v.replace(",", "") and f in ocr.fields_named(a["name"]) for a in found), (f, found)


# ---------- Phase 5 ----------
def words(lines=LINES):
    out = []
    for k, (a, b) in enumerate(lines):
        for x, t in ((0, a), (400, b)):
            w = 12 * len(t)
            out.append([[[x, 40 * k], [x + w, 40 * k], [x + w, 40 * k + 20], [x, 40 * k + 20]], t, 0.95])
    return out


def raw(values, b=None, finished=True, lp=-0.001):
    t = {"lp_first": lp, "lp_mean": lp, "lp_min": lp, "lp_margin": 6.0, "tokens": 5}
    b = b if b is not None else "\n".join(f"{f} | {v} | {f}" for f, v in values.items() if v) + "\nSERVICE | 2,500 | service"
    return {"fields": {f: {"read": True, "value": v, "token": t, "blank_share": 0.001 if v else 0.99} for f, v in values.items()},
            "text_b": b, "finished_b": finished}


def test_edit_distance():
    assert signals.edit_distance("kitten", "sitting") == 3 and signals.similarity("", "") == 1 and signals.similarity("12", "") == 0
    lib = pytest.importorskip("rapidfuzz.distance").Levenshtein
    r = np.random.default_rng(0)
    for _ in range(200):
        a, b = ("".join(r.choice(list("0123"), r.integers(0, 8))) for _ in "ab")
        assert signals.edit_distance(a, b) == lib.distance(a, b)


def test_a_right_receipt():
    x = signals.features(raw(TRUE), words())
    for f in FIELDS:
        s = x[f]
        assert (s["ocr_right_line"], s["ocr_conflict"], s["second_agrees"], s["sum_holds"], s["sum_fails"]) == (1, 0, 1, 1, 0), (f, s)
    assert len(signals.columns(signals.DESIGN)) == 19 and set(signals.columns(signals.GROUPS)) <= set(x["tax"])


def test_wrong_change_points_away_from_total():
    x = signals.features(raw(TRUE | {"change": "90,000"}), words())
    assert (x["total"]["sum_holds"], x["total"]["sum_fails"]) == (1, 1)
    assert (x["change"]["sum_holds"], x["change"]["sum_fails"]) == (0, 1) and x["change"]["ocr_conflict"] == 1
    assert x["subtotal"]["sum_fails"] == 0


def test_copied_total_is_not_rewarded():
    """The mistake found on 70 part R receipts: no subtotal printed, total copied into it."""
    lines = [("ITEM", "20,000"), ("ITEM", "16,000"), ("TOTAL", "36,000"), ("CASH", "51,000"), ("CHANGE", "15,000")]
    v = dict(subtotal="36,000", tax="", total="36,000", cash="51,000", change="15,000")
    s = signals.features(raw(v, b="TOTAL | 36,000 | total\nCASH | 51,000 | cash\nCHANGE | 15,000 | change"), words(lines))["subtotal"]
    assert (s["sum_holds"], s["sum_fails"], s["ocr_right_line"], s["second_agrees"], s["same_as_other"]) == (0, 0, 0, 0, 1)


def test_gap_under_an_unknown_name_gives_no_verdict():
    lines = [("SUBTOTAL", "50,000"), ("OTHERS", "7,000"), ("TOTAL", "57,000")]
    v = dict(subtotal="50,000", tax="", total="57,000", cash="", change="")
    assert signals.features(raw(v, b=""), words(lines))["total"]["sum_fails"] == 0
    assert signals.features(raw(v | {"total": "59,000"}, b=""), words(lines))["total"]["sum_fails"] == 1


def test_failed_checks_are_not_agreement():
    blank = TRUE | {"tax": ""}
    s = signals.features(raw(blank, b="no idea"), words())["tax"]
    assert math.isnan(s["second_agrees"]) and s["ocr_conflict"] == 1 and not s["no_check"]
    s = signals.features(raw(blank), [])["tax"]
    assert math.isnan(s["ocr_conflict"]) and s["second_agrees"] == 1 and not s["no_check"]
    assert signals.features(raw(blank, b="x"), [])["tax"]["no_check"]


def test_doubt_keeps_near_certainties_apart():
    assert signals.doubt(math.log(.99)) == pytest.approx(-2) and signals.doubt(math.log(.9999)) == pytest.approx(-4) and signals.doubt(0) == -9


# ---------- Phase 6 ----------
def toy(n=300, seed=0, missing=0.0):
    r = np.random.default_rng(seed)
    rows = []
    for g in range(n):
        for f in FIELDS:
            x = {c: float(v) for c, v in zip(signals.columns(signals.GROUPS), r.normal(size=40))}
            y = r.random() < 1 / (1 + math.exp(-(2 + 1.5 * x["second_agrees"] - x["sum_fails"])))
            if r.random() < missing:
                x["second_agrees"] = math.nan
            rows.append({"x": x | {"unread": False, "no_check": False}, "correct": y, "group": g})
    return rows


@pytest.mark.parametrize("strength", [0.1, 10.0])
def test_solver_matches_scikit_learn(strength):
    lm = pytest.importorskip("sklearn.linear_model")
    rows = toy()
    X, y = signals.matrix(rows, signals.DESIGN), np.array([r["correct"] for r in rows], float)
    w, b = confidence.newton(X, y, strength)
    ref = lm.LogisticRegression(C=1 / strength, tol=1e-10, max_iter=10000).fit(X, y)
    assert np.allclose(w, ref.coef_[0], atol=1e-4) and b == pytest.approx(ref.intercept_[0], abs=1e-4)


def test_solver_survives_perfect_separation():
    Z = np.linspace(-1, 1, 50)[:, None]
    w, _ = confidence.newton(Z, (Z[:, 0] > 0).astype(float), 0.1)
    assert np.isfinite(w).all() and w[0] > 0


def test_folds_keep_groups_whole():
    g = np.repeat(np.arange(53), 5)
    f = confidence.folds(g)
    assert all(len(set(f[g == k])) == 1 for k in range(53)) and np.bincount(f).max() - np.bincount(f).min() <= 5


def test_no_leak_from_held_out_receipts():
    """The scaling-leak test: changing held-out inputs must not change the model used on them."""
    rows = toy(60)
    f = confidence.folds(np.array([r["group"] for r in rows]))
    seen = []
    confidence.held_out(rows, trainer=lambda train, held: seen.append((train, held)) or np.zeros(len(held)))
    for train, held in seen:
        assert not {r["group"] for r in train} & {r["group"] for r in held}
    train = seen[0][0]
    before = confidence.fit(train)
    for r in seen[0][1]:
        r["x"] = {k: 1e6 if isinstance(v, float) else v for k, v in r["x"].items()}
    assert confidence.fit(train) == before and len(f) == len(rows)


def test_missing_input_is_neutral_and_unchecked_goes_to_a_person():
    rows = toy(missing=0.1)
    m = confidence.fit(rows)
    i = m["inputs"].index("second_agrees")
    r = {"x": dict(rows[0]["x"]), "group": 0}
    a = confidence.score(m, [{"x": r["x"] | {"second_agrees": math.nan}}])
    b = confidence.score(m, [{"x": r["x"] | {"second_agrees": m["mean"][i]}}])
    assert a[0] == pytest.approx(b[0]) and np.isfinite(a).all()
    assert confidence.score(m, [{"x": r["x"] | {"no_check": True}}, {"x": r["x"] | {"unread": True}}]).tolist() == [0, 0]


def test_whole_column_missing():
    rows = toy(40)
    for r in rows:
        r["x"]["sharpness"] = math.nan
    assert np.isfinite(confidence.score(confidence.fit(rows, signals.DESIGN + ("quality",)), rows)).all()


def test_bootstrap_is_paired_and_keeps_receipts_whole():
    g = np.repeat(np.arange(40), 5)
    draws = bootstrap.resamples(g, 50)
    assert all(np.all(np.bincount(g[d], minlength=40) % 5 == 0) for d in draws)
    r = np.random.default_rng(1)
    y = r.random(200) < .8
    good, bad = y + r.normal(0, .3, 200), r.random(200)
    assert bootstrap.compare_aurc(good, good, y, draws) == (0, 0, 0)
    d, low, high = bootstrap.compare_aurc(good, bad, y, draws)
    assert low <= d <= high < 0 and bootstrap.verdict(low, high) == "better" and bootstrap.verdict(-1, 1) == "inconclusive"
