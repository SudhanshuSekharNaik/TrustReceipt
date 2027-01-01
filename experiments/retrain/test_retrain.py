import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "experiments/threshold"), str(ROOT / "experiments/blank_step"), str(Path(__file__).resolve().parent)]

import lora
import numpy as np
import pytest
import torch
from compare_retrain import keep
from fake_cord import dataset
from halves import make
from PIL import Image
from tiny_model import tiny
from train_read import read

from src import data, readings
from src.decoder import Decoder
from src.official import FIELDS, normalise

IMG = Image.new("RGB", (64, 64), "white")
MESSY = {"sub_total": [{"subtotal_price": "9"}, {"subtotal_price": ["1,000", "2,000"]}], "total": {"total_price": "Rp. 3.000,00", "cashprice": "TUNAI"}}


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(lora, "EPOCHS", 25)
    monkeypatch.setattr(lora, "RATE", 2e-2)
    monkeypatch.setattr(lora, "BATCH", 2)


def test_the_answer_agrees_with_the_official_label():
    for parse in (MESSY, {}, data.truth(dataset(1)[0])["gt_parse"]):
        text = lora.answer(parse)
        assert list(json.loads(text)) == list(lora.ORDER)
        got = readings.parse_a(text)
        assert {f: normalise(got[f]["value"]) for f in FIELDS} == data.labels({"gt_parse": parse})
    assert '"total": "", "subtotal": "", "tax": "", "cash": "", "change": ""' in readings.PROMPTS_A["both"]      # same order as the prompt


def test_new_corrections_change_nothing_and_only_they_are_trained():
    model, proc = tiny()
    model.requires_grad_(False)
    dec = Decoder(model, proc)
    before = dec.run(IMG, "read", 8)
    parts = lora.add_lora(model)
    after = dec.run(IMG, "read", 8)
    assert before["text"] == after["text"] and [s["lp"] for s in before["steps"]] == [s["lp"] for s in after["steps"]]
    assert len(parts) == 2 * 4 * 2 and all(n.endswith(("up", "down")) for n in parts)            # layers, places, parts


def test_the_loss_is_what_the_decoder_sees():
    """Training and reading must use the same positions, or the lesson would not carry over."""
    model, proc = tiny()
    dec = Decoder(model.requires_grad_(False), proc)
    text = dec.run(IMG, "read", 6)
    ids = [s["id"] for s in text["steps"]]
    dec.tok = lambda *a, **k: {"input_ids": ids}
    whole = float(lora.loss_of(dec, IMG, "read", "")) * (len(ids) + 1)
    x = Decoder(model, proc)
    st = x._start(x.inputs(IMG, "read"))
    by_hand = 0.0
    for t in ids + [model.generation_config.eos_token_id]:
        by_hand -= float(x._logprobs(st["hidden"])[t])
        x._advance(st, t)
    assert whole == pytest.approx(by_hand, rel=1e-3)


def test_it_learns_an_answer_and_can_be_saved(tmp_path):
    model, proc = tiny()
    dec = Decoder(model.requires_grad_(False), proc)
    parts = lora.add_lora(model)
    old = {n: p.clone() for n, p in model.named_parameters() if n not in parts}
    means = lora.train(dec, [0, 1, 2, 3], lambda i: (IMG, '{"total": "5"}'), "read", seed=0, log=lambda t: None)
    assert means[-1] < 0.5 * means[0]
    assert all(torch.equal(p, old[n]) for n, p in model.named_parameters() if n in old)           # Qwen itself did not move
    torch.save({n: p.detach() for n, p in parts.items()}, tmp_path / "l.pt")
    fresh, _ = tiny()
    again = lora.add_lora(fresh.requires_grad_(False))
    for n, v in torch.load(tmp_path / "l.pt", weights_only=True).items():
        again[n].data.copy_(v)
    assert Decoder(fresh, proc).run(IMG, "read", 8)["text"] == dec.run(IMG, "read", 8)["text"]


def test_one_broken_loss_does_not_waste_the_run(monkeypatch):
    model, proc = tiny()
    dec = Decoder(model.requires_grad_(False), proc)
    lora.add_lora(model)
    real, calls = lora.loss_of, []

    def sometimes(*a):
        calls.append(1)
        return real(*a) * (float("nan") if len(calls) == 95 else 1.0)
    monkeypatch.setattr(lora, "loss_of", sometimes)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self, *a, **k: None)      # on a GPU the scaler leaves the step out
    assert all(np.isfinite(lora.train(dec, [0, 1, 2, 3], lambda i: (IMG, "5"), "read", seed=0, log=lambda t: None)))


def test_reading_has_the_shape_the_signals_need():
    model, proc = tiny()
    got = read(Decoder(model, proc), IMG, "read")
    assert set(got["fields"]) == set(FIELDS) and set(got) == {"fields", "text_a", "finished_a"}

    class Broken:
        def run(self, *a):
            raise FloatingPointError
    assert not any(f["read"] for f in read(Broken(), IMG, "read")["fields"].values())


def test_halves_never_share_a_look_alike():
    class Rows(list):
        def __getitem__(self, k):
            return [r[k] for r in self] if isinstance(k, str) else list.__getitem__(self, k)
    halves, groups = make(Rows(dataset(60)))
    assert sorted(halves[0] + halves[1]) == list(range(60)) and abs(len(halves[0]) - 30) <= 2
    assert groups[5] == groups[17] and not {groups[i] for i in halves[0]} & {groups[i] for i in halves[1]}


def test_the_rule_for_keeping_it():
    assert keep({"accuracy": [.01, .001, .02], "aurc": [-.001, -.01, .01]})
    assert not keep({"accuracy": [.01, -.001, .02], "aurc": [-.001, -.01, .01]})
    assert not keep({"accuracy": [.01, .001, .02], "aurc": [.001, -.01, .01]})


def test_the_step_size_rises_and_falls():
    rates = [lora.rate_at(k, 100) for k in range(100)]
    assert rates[0] < rates[9] and np.argmax(rates) in (9, 10) and 0 < rates[-1] < rates[50]
