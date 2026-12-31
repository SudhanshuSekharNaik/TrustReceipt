"""Read payment lines with one of the candidate models. One process per GPU.

    python experiments/second_reader/read_second.py --name granite --part R --limit 40 --out /kaggle/working/second --shard 0 --of 2
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from second import CANDIDATES, clean

from src import data
from src.config import CFG, set_seed
from src.decoder import shrink
from src.readings import PROMPT_B, parse_b
from src.store import save_json


def load(name, dtype):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(CANDIDATES[name])
    if name == "gemma" and hasattr(proc.image_processor, "max_soft_tokens"):
        proc.image_processor.max_soft_tokens = 1120          # the setting its model card advises for small print
    model = AutoModelForImageTextToText.from_pretrained(CANDIDATES[name], dtype=dtype, device_map={"": 0})
    return model.eval().requires_grad_(False), proc


@torch.inference_mode()
def read(model, proc, img, dtype, most=320):
    """The same prompt, image size and length limit as the submitted reading B."""
    msg = [{"role": "user", "content": [{"type": "image", "image": shrink(img, CFG["extractor"]["max_pixels"])}, {"type": "text", "text": PROMPT_B}]}]
    x = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    x = {k: v.to(model.device, dtype) if torch.is_floating_point(v) else v.to(model.device) for k, v in x.items() if torch.is_tensor(v)}
    out = model.generate(**x, max_new_tokens=most, do_sample=False)[0, x["input_ids"].shape[1]:]
    return {"text": proc.decode(out, skip_special_tokens=True).strip(), "finished": len(out) < most}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=list(CANDIDATES))
    ap.add_argument("--part", required=True, choices=["R", "C"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    set_seed()

    folder = Path(a.out) / a.name
    ids = data.part(a.part)[:a.limit][a.shard::a.of]
    todo = [i for i in ids if not (folder / f"{i:04d}.json").exists()]
    print(f"{a.name}: {len(todo)} to read", flush=True)
    if not todo:
        return
    train = data.load_cord("train")
    dtype = torch.float16
    model, proc = load(a.name, dtype)

    # The T4 has no native bfloat16, so half precision is tried first. Some models break in it: then use bfloat16.
    probe = [read(model, proc, data.image_of(train[i]), dtype) for i in data.part("R")[:3]]
    if not any(parse_b(clean(t["text"]), True)["ok"] for t in probe):
        print(f"{a.name}: unusable in float16, trying bfloat16", flush=True)
        del model
        torch.cuda.empty_cache()
        dtype = torch.bfloat16
        model, proc = load(a.name, dtype)

    start = time.time()
    for k, i in enumerate(todo, 1):
        save_json(folder / f"{i:04d}.json", {**read(model, proc, data.image_of(train[i]), dtype), "dtype": str(dtype)})
        if k % 10 == 0 or k == len(todo):
            each = (time.time() - start) / k
            print(f"  {a.name} {k}/{len(todo)}, {each:.1f} s each, about {each * (len(todo) - k) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
