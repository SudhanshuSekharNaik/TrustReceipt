"""Compare Reading A prompts on part R. One GPU: python try_prompts.py. Two: add --shard 0 --of 2 and --shard 1 --of 2."""
import argparse

from src import data, readings
from src.config import CACHE, CFG
from src.store import resume


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["rule", "order", "both"], choices=list(readings.PROMPTS_A))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args(argv)

    from src.decoder import Decoder, load
    ids = data.part("R")[a.shard::a.of]
    train = data.load_cord("train")
    dec = Decoder(*load(CFG["extractor"]))
    for name in a.names:
        folder = readings.trial_folder(CACHE, name)
        print("prompt:", name, flush=True)
        resume(ids, lambda i: folder / f"{i:04d}.json",
               lambda i: readings.try_prompt(dec, data.image_of(train[i]), name),
               log=lambda text: print(text, flush=True))


if __name__ == "__main__":
    main()
