import json
import math

import numpy as np
import pytest
import torch
from fake_cord import receipt
from tiny_model import library, tiny

from src import readings
from src.decoder import Decoder, shrink, value_span_stats
from src.official import FIELDS


@pytest.mark.parametrize("seed", range(4))
def test_our_loop_matches_the_library(seed):
    dec = Decoder(*tiny(seed))
    img = receipt(seed)["image"]
    ids, lps = library(dec, img, "read this", 40)
    out = dec.run(img, "read this", 40)
    ours = [s["id"] for s in out["steps"]]
    assert ours == [i for i in ids if i not in dec.stop] and len(ours) > 5
    assert np.allclose([s["lp"] for s in out["steps"]], lps[:len(ours)], atol=1e-4)


def scripted(answer, probs, merges=()):
    """A decoder whose network is replaced by a script: at each point of the text, given next-token probabilities."""
    dec = Decoder(*tiny(merges=merges))
    ids, n = dec.tok(answer, add_special_tokens=False)["input_ids"], len(dec.tok)

    class Cache:
        seen = []

        def crop(self, k):
            del self.seen[k:]
    cache = Cache()
    cache.seen = []
    dec._start = lambda x: {"cache": cache, "hidden": torch.zeros(1)}
    dec._advance = lambda st, t: cache.seen.append(t)

    def lp(_):
        text, k = dec.tok.decode(cache.seen), len(cache.seen)
        p = torch.full((n,), 1e-9, dtype=torch.double)
        table = probs(text) or {dec.tok.decode([ids[k]]) if k < len(ids) else "<|im_end|>": 1.0}
        for s, v in table.items():
            p[dec.tok.convert_tokens_to_ids(s) if s.startswith("<|") else dec.tok(s, add_special_tokens=False)["input_ids"][0]] = v
        return torch.log(p / p.sum())
    dec._logprobs = lp
    return dec, cache


JSON = '{"subtotal": "60,000", "tax": "", "total": "66,000", "cash": "", "change": ""}'


@pytest.mark.parametrize("merges", [(), (('"', '"'),)])
def test_blank_share_does_not_depend_on_how_quotes_are_split(merges):
    """Tax: true chance of blank is 0.7. One tokenizer writes "" as two tokens, the other as one."""
    def probs(text):
        if text.endswith('"tax": '):
            return {'"': 1.0} if not merges else {'""': 0.6, '"': 0.4}
        if text.endswith('"tax": "'):
            return {'"': 0.7, "9": 0.3} if not merges else {'"': 0.25, "9": 0.75}      # 0.6 + 0.4 x 0.25 = 0.7
        return None
    dec, cache = scripted(JSON, probs, merges)
    out = dec.run(receipt(1)["image"], "x", 200, readings.DECIDE)
    assert out["text"] == JSON                                       # looking ahead must not disturb the answer
    assert out["blank_share"]["tax"] == pytest.approx(0.7, abs=1e-6)
    assert out["blank_share"]["total"] == pytest.approx(0, abs=1e-6)
    assert set(out["blank_share"]) == set(FIELDS)


def test_look_ahead_leaves_a_real_cache_unchanged():
    dec = Decoder(*tiny(1))
    img = receipt(1)["image"]
    plain = dec.run(img, "read this", 15)
    import re
    always = dec.run(img, "read this", 15, {"x": re.compile("")})     # look ahead at every single step
    assert [s["id"] for s in plain["steps"]] == [s["id"] for s in always["steps"]]
    assert np.allclose([s["lp"] for s in plain["steps"]], [s["lp"] for s in always["steps"]], atol=1e-5)
    assert 0 <= always["blank_share"]["x"] <= 1


def test_parse_a():
    p = readings.parse_a('```json\n{"subtotal": "60.000", "tax": "", "total": "Rp 66,000", "cash": null, "change": "4,')
    assert [p[f]["value"] for f in FIELDS] == ["60.000", "", "Rp 66,000", "", ""]
    assert [p[f]["read"] for f in FIELDS] == [True, True, True, True, False]      # blank is not the same as lost


def test_token_stats_cover_the_value_only():
    steps = [{"start": i, "end": i + 1, "lp": -float(i), "lp2": -float(i) - 2} for i in range(len(JSON))]
    p = readings.parse_a(JSON)
    s, e = p["total"]["start"], p["total"]["end"]
    t = value_span_stats(steps, s, e)
    assert JSON[s:e] == "66,000" and t["tokens"] == 6 and t["lp_first"] == -s and t["lp_min"] == -(e - 1) and t["lp_margin"] == 2
    assert t["lp_mean"] == pytest.approx(-(s + e - 1) / 2)
    b = p["tax"]
    assert JSON[b["start"]:b["end"]] == '"' and value_span_stats(steps, b["start"], b["end"])["tokens"] == 1


def test_parse_b_failure_is_not_blank():
    good = readings.parse_b("SUBTOTAL | 60,000 | subtotal\nSVC 5% | 3,000 | service\nTOTAL | 63,000 | total\nTOTAL | 64,000 | Total")
    assert good["ok"] and good["values"]["total"] == "64,000" and good["values"]["tax"] == ""
    assert not readings.parse_b("I cannot read this")["ok"]
    assert not readings.parse_b("TOTAL | 63,000 | total\nCASH | 100,0", finished=False)["ok"]


def test_read_receipt_is_complete_and_saves():
    raw = readings.read_receipt(Decoder(*tiny()), receipt(2)["image"])
    json.dumps(raw)
    assert set(raw["fields"]) == set(FIELDS)
    kinds = {x["kind"] for x in readings.score(raw, {f: "1000" for f in FIELDS})}
    assert kinds <= {"not recovered", "missed", "wrong amount", "right"}


def test_shrink_and_run_key():
    from PIL import Image
    im = shrink(Image.new("RGB", (3000, 4000)), 1_000_000)
    assert im.width * im.height <= 1_000_000 and math.isclose(im.width / im.height, .75, abs_tol=.01)
    c = {"model": "a/b", "precision": "half"}
    assert readings.run_key(c) == readings.run_key(dict(c)) != readings.run_key({**c, "precision": "4bit"})


def test_two_readers_share_the_work_without_overlap(monkeypatch, tmp_path):
    import read_part
    from src import data, decoder
    rows = [receipt(i) for i in range(7)]
    (tmp_path / "s.json").write_text(json.dumps({"parts": {"R": [0], "C1": [1, 3, 5], "C2": [2, 4, 6]}}))
    whole = data.part
    seen = []
    monkeypatch.setattr(data, "part", lambda name: whole(name, tmp_path / "s.json"))
    monkeypatch.setattr(data, "load_cord", lambda split: rows)
    monkeypatch.setattr(decoder, "load", lambda cfg: tiny())
    monkeypatch.setattr(read_part, "CACHE", tmp_path)
    real = readings.read_receipt
    monkeypatch.setattr(readings, "read_receipt", lambda dec, img: seen.append(1) or real(dec, img))
    for shard in "01":
        read_part.main(["--part", "C", "--shard", shard, "--of", "2"])
    files = sorted(p.stem for p in (tmp_path / readings.run_key() / "train").glob("*.json"))
    assert files == ["0001", "0002", "0003", "0004", "0005", "0006"] and len(seen) == 6
    read_part.main(["--part", "C"])                            # all done: must not read anything again
    assert len(seen) == 6
