import csv

import numpy as np
import pytest
from fake_cord import dataset

import predict
import reproduce
from src import data, final, pipeline, readings, table
from src.official import FIELDS
from src.store import save_json


@pytest.fixture
def ready(monkeypatch, tmp_path):
    """A tiny confidence model and a reader that answers from the labels."""
    from src import confidence, signals
    n = len(signals.columns(signals.DESIGN))
    model = {"groups": list(signals.DESIGN), "mean": [0.0] * n, "spread": [1.0] * n, "weights": [0.1] * n, "intercept": 1.0, "reading_run": readings.run_key()}
    save_json(tmp_path / "confidence_model.json", model)
    save_json(tmp_path / "phase_09_validation.json", {"baseline_kind": "first", "thresholds": {
        "method@0.05": {"threshold": .1}, "baseline@0.05": {"threshold": .5}, "method@0.02": {"threshold": .2}, "baseline@0.02": {"threshold": None}}})
    for module in (predict, reproduce):
        monkeypatch.setattr(module, "ARTIFACTS", tmp_path)
    t = {"lp_first": -.01, "lp_mean": -.01, "lp_min": -.01, "lp_margin": 4.0, "tokens": 3}
    monkeypatch.setattr(readings, "read_receipt", lambda dec, img: {
        "fields": {f: {"read": True, "value": "60.000,00", "token": t, "blank_share": .01} for f in FIELDS}, "text_b": "", "finished_b": True})
    monkeypatch.setattr(pipeline, "look", lambda img: {"words": [[[[0, 0], [9, 0], [9, 5], [0, 5]], "60,000", .9]], "picture": {"tilt": None}})
    return tmp_path


def test_predict_writes_the_asked_columns_and_survives_a_bad_file(ready):
    folder = ready / "photos"
    folder.mkdir()
    img = dataset(1)[0]["image"]
    img.save(folder / "a.jpg"), img.save(folder / "b.png"), img.save(folder / "b.jpg")
    (folder / "broken.jpg").write_text("not an image")
    (folder / "notes.txt").write_text("ignored")
    predict.main(["--images", str(folder), "--out", str(ready / "new" / "p.csv")], decoder=object())
    rows = list(csv.DictReader(open(ready / "new" / "p.csv")))
    assert list(rows[0]) == ["receipt_id", "field", "value", "confidence", "accepted"] and len(rows) == 20
    assert [rows[k]["receipt_id"] for k in (0, 5, 10, 15)] == ["a", "b.jpg", "b.png", "broken"]
    assert rows[0]["value"] == "60,000" and rows[0]["accepted"] == "True" and 0 <= float(rows[0]["confidence"]) <= 1
    assert all(r["value"] == "" and float(r["confidence"]) == 0 and r["accepted"] == "False" for r in rows[15:])


def test_predict_goes_on_after_the_model_breaks_on_one_image(ready, monkeypatch):
    folder, good = ready / "photos", readings.read_receipt
    folder.mkdir()
    for name in ("a", "b"):
        data.image_of(dataset(1)[0]).save(folder / f"{name}.png")
    calls = []

    def breaks_once(dec, img):
        calls.append(1)
        if len(calls) == 1:
            raise FloatingPointError("non-finite")
        return good(dec, img)
    monkeypatch.setattr(readings, "read_receipt", breaks_once)
    predict.main(["--images", str(folder), "--out", str(ready / "p.csv")], decoder=object())
    rows = list(csv.DictReader(open(ready / "p.csv", encoding="utf-8")))
    assert len(rows) == 10
    assert all(r["value"] == "" and float(r["confidence"]) == 0 and r["accepted"] == "False" for r in rows if r["receipt_id"] == "a")
    assert all(r["value"] for r in rows if r["receipt_id"] == "b")


def test_predict_says_so_when_there_are_no_images(tmp_path):
    with pytest.raises(SystemExit, match="No images"):
        predict.main(["--images", str(tmp_path)])


def test_reproduce_and_quick_give_the_same_table(ready, monkeypatch, capsys):
    ds = dataset(12)

    class Rows(list):
        def __getitem__(self, k):
            return [r[k] for r in self] if isinstance(k, str) else list.__getitem__(self, k)
    monkeypatch.setattr(data, "load_cord", lambda split: Rows(ds))
    monkeypatch.setattr(pipeline, "CACHE", ready / "cache")
    monkeypatch.setattr(reproduce, "ROOT", ready), monkeypatch.setattr(reproduce, "REPORT", ready / "report")
    (ready / "report").mkdir()
    monkeypatch.setattr(reproduce, "decoder_when_needed", lambda: lambda: None)
    reproduce.main([])
    (ready / "reproduced").rename(ready / "predictions")
    first = (ready / "predictions" / "results_table.md").read_text()
    reproduce.main(["--quick"])
    assert (ready / "report" / "results_table.md").read_text() == first and first.count("\n") == 10
