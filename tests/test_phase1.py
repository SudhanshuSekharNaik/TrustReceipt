import json

import pytest
from fake_cord import dataset, receipt

from src import audit, data
from src.official import FIELDS


def gts(rows):
    return [data.truth(r) for r in rows]


def test_split_is_exact_repeatable_and_keeps_groups_whole():
    g = list(range(100))
    for a, b in ((1, 2), (2, 3), (50, 51)):
        g[b] = g[a]
    s = data.make_split(g, {"R": 25, "C1": 37, "C2": 38}, 7)
    assert [len(s[k]) for k in ("R", "C1", "C2")] == [25, 37, 38]
    assert sorted(sum(s.values(), [])) == list(range(100))
    assert s == data.make_split(g, {"R": 25, "C1": 37, "C2": 38}, 7) != data.make_split(g, {"R": 25, "C1": 37, "C2": 38}, 8)
    where = {i: k for k, v in s.items() for i in v}
    assert where[1] == where[2] == where[3] and where[50] == where[51]


def test_saved_split_cannot_change(tmp_path):
    p = tmp_path / "s.json"
    assert data.save_split({"R": [0], "C1": [1], "C2": [2]}, {}, p)
    assert not data.save_split({"R": [0], "C1": [1], "C2": [2]}, {}, p)
    with pytest.raises(RuntimeError):
        data.save_split({"R": [1], "C1": [0], "C2": [2]}, {}, p)
    assert data.part("C", p) == [1, 2]


def test_lookalikes_found():
    rows = dataset(30)
    prints, keys = [data.fingerprint(data.image_of(r)) for r in rows], [data.text_key(g) for g in gts(rows)]
    totals = [data.labels(g)["total"] for g in gts(rows)]
    groups, pairs = data.group_lookalikes(prints, keys, totals, 10)
    assert groups[17] == groups[5] and any({p["a"], p["b"]} == {5, 17} for p in pairs)
    # similar white images with different totals must stay apart
    assert data.group_lookalikes([0, 0, 0], ["a", "b", "c"], ["1000", "2000", ""], 10)[1] == []


@pytest.mark.parametrize("text,yes", [("45,000", 1), ("Rp. 45.000", 1), ("Rp45.000", 1), ("-5,000", 1), ("(5,000)", 1),
                                      ("PB1", 0), ("10%", 0), ("TOTAL", 0), ("2x", 0)])
def test_is_amount(text, yes):
    assert audit.is_amount(text) == bool(yes)


def test_rows_names_and_statuses():
    plain, svc, card, hidden = gts([receipt(1), receipt(2, service=True), receipt(3, card=True), receipt(4, hide_tax=True)])
    names = {r["name"] for r in audit.printed_rows(plain)}
    assert {"PB1", "GRAND TOTAL", "TUNAI"} <= names
    assert audit.bill_status(plain)[0] == "adds up" and audit.bill_status(svc)[0] == "adds up with service"
    assert audit.payment_status(data.labels(plain)) == ("adds up", 0)
    assert audit.payment_status(data.labels(card))[0] == "untestable"
    leads = audit.incomplete_labels([hidden], [data.labels(hidden)])
    assert [x["field"] for x in leads] == ["tax"]
    assert not audit.incomplete_labels([plain], [data.labels(plain)])


def test_rates_formats_and_boxes():
    rows = dataset(30)
    g = gts(rows)
    labs = [data.labels(x) for x in g]
    r = audit.rescue_rates(g, labs)
    assert r["loose_rule_accepts"] >= r["named_rule_accepts"] >= 0 < r["wrong_totals_tried"]
    shapes, cut = audit.format_table(g)
    assert any(s.startswith("Rp. ") for s in shapes["total"]) and cut == []
    assert audit.format_table([{"gt_parse": {"total": {"total_price": "60.000,00"}}}])[1][0]["normalised"] == "60000"
    assert all(audit.times_printed(g, labs)[f][0] == 0 for f in FIELDS)       # every label is printed somewhere
    assert audit.tilt(g[0]) == 0 and audit.bad_boxes(g[0], rows[0]["image"].size) == 0
    assert audit.bad_boxes(g[0], (1, 1)) > 0
    assert audit.repeated_keys([{"gt_parse": {"total": [{"total_price": "1"}, {"total_price": "2"}]}}]) == {"total": [0]}


def test_schema_check_explains_itself():
    ok = gts(dataset(2))
    assert audit.check_schema(ok)
    broken = json.loads(json.dumps(ok[0]))
    del broken["valid_line"][0]["words"][0]["quad"]
    with pytest.raises(ValueError, match="quad"):
        audit.check_schema([broken])


def test_bill_with_two_charges():
    """Like CORD train receipt 0: 1,346,000 + 144,695 + service 100,950 - rounding 45 = 1,591,600."""
    gt = data.truth(receipt(5, service=True, rounding=-45))
    lab = data.labels(gt)
    assert len(audit.named_charges(gt)) == 2
    table, unexplained = audit.compare_bill_rules([gt], [lab])
    assert (table["one named charge"]["right"], table["any named charges"]["right"]) == (0, 1) and unexplained == []
    assert audit.possible_sums([("SERVICE", (1,), 100), ("ROUNDING", (1, -1), 5)]) == {0, 100, 5, -5, 105, 95}


def test_small_leftovers_need_the_looser_rule():
    gt = data.truth(receipt(6))
    lab = data.labels(gt)
    lab["total"] = str(int(lab["total"]) + 3)                  # off by 3 rupiah, with no rounding line printed
    table, unexplained = audit.compare_bill_rules([gt], [lab])
    assert table["any named charges"]["right"] == 0 and table["any, within 5"]["right"] == 1
    assert unexplained == [(0, 3)]
