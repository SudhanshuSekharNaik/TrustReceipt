"""Teach one Qwen on each half of train, and let it read the other half. One process per GPU.

    python train_read.py --out /kaggle/working/retrain --shard 0 --of 2
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

import torch
from lora import add_lora, answer, train

from src import data, readings
from src.config import CFG, set_seed
from src.decoder import Decoder, load, shrink, value_span_stats
from src.store import load_json, resume, save_json


def read(dec, img, prompt):
    """Reading A only, saved like src.readings.read_receipt does. Reading B stays with the first Qwen, as an outside check."""
    try:
        a = dec.run(img, prompt, CFG["extractor"]["max_new_tokens"]["A"], readings.DECIDE)
    except FloatingPointError:                                   # the model broke on this picture: nothing was read
        a = {"text": "", "steps": [], "finished": False, "blank_share": {}}
    fields = {}
    for f, p in readings.parse_a(a["text"]).items():
        fields[f] = {"read": p["read"], "value": p["value"], "blank_share": a["blank_share"].get(f),
                     "token": value_span_stats(a["steps"], p["start"], p["end"]) if p["read"] else None}
    return {"fields": fields, "text_a": a["text"], "finished_a": a["finished"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    out, log = Path(a.out), lambda text: print(text, flush=True)
    halves, prompt = load_json(out / "halves.json"), readings.PROMPTS_A[readings.chosen()]
    rows = data.load_cord("train")

    def picture(i):
        return shrink(data.image_of(rows[i]), CFG["extractor"]["max_pixels"])

    for half in range(2)[a.shard::a.of]:
        learn, other = halves[half], halves[1 - half]
        if all((out / "read" / f"{i:04d}.json").exists() for i in other):
            continue
        set_seed()
        dec = Decoder(*load(CFG["extractor"]))
        parts, saved, start = add_lora(dec.model), out / f"lora_{half}.pt", time.time()
        if saved.exists():
            for name, value in torch.load(saved, map_location="cpu", weights_only=True).items():
                parts[name].data.copy_(value)
        else:
            log(f"half {half}: learning from {len(learn)} receipts, {sum(p.numel() for p in parts.values()) / 1e6:.1f} million new numbers")
            img, text = picture(learn[0]), answer(data.truth(rows[learn[0]])["gt_parse"])
            log(f"Qwen writes now: {dec.run(img, prompt, 128)['text']!r}\nIt should learn:  {text!r}")
            losses = train(dec, learn, lambda i: (picture(i), answer(data.truth(rows[i])["gt_parse"])), prompt, seed=CFG["seed"], log=log)
            peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
            save_json(out / f"training_{half}.json", {"loss": losses, "minutes": (time.time() - start) / 60, "peak_gb": peak})
            torch.save({n: p.detach().cpu() for n, p in parts.items()}, out / f"lora_{half}.tmp")
            os.replace(out / f"lora_{half}.tmp", saved)                       # all of it or nothing, also when the session is killed
        dec.model.eval().requires_grad_(False)
        resume(other, lambda i: out / "read" / f"{i:04d}.json", lambda i: read(dec, picture(i), prompt), every=20, log=log)
        del dec, parts
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
