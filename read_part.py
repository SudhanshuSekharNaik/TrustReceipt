"""Read part of the train split with the frozen extractor. Safe to stop and restart.

One GPU:   python read_part.py --part C
Two GPUs:  start it twice, with --shard 0 --of 2 and --shard 1 --of 2 (the Phase 2 notebook does this).
"""
import argparse

from src import data, readings
from src.config import CACHE, CFG
from src.store import resume


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["R", "C1", "C2", "C", "RC"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args(argv)

    folder = CACHE / readings.run_key() / "train"
    whole = data.part("R") + data.part("C") if a.part == "RC" else data.part(a.part)
    ids = whole[a.shard::a.of]                                # every n-th receipt, so shards never overlap
    if all((folder / f"{i:04d}.json").exists() for i in ids):
        print("nothing to do", flush=True)
        return

    from src.decoder import Decoder, load
    train = data.load_cord("train")
    dec = Decoder(*load(CFG["extractor"]))
    resume(ids, lambda i: folder / f"{i:04d}.json",
           lambda i: readings.read_receipt(dec, data.image_of(train[i])),
           every=10, log=lambda text: print(text, flush=True))


if __name__ == "__main__":
    main()
