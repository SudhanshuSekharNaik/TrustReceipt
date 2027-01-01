"""Retraining Qwen a little, with LoRA written by hand.

Fixed before anything was run:
- The 800 train receipts are cut into two halves. Look-alikes stay together. One Qwen learns from each half and reads the other,
  so every receipt is read by a model that never saw it. Validation and test are not used. No label is changed.
- LoRA: Qwen's own weights stay frozen. Each attention layer gets a small correction, and only the corrections are trained.
- The settings below are ordinary ones. They are not tuned, and there is one run.
- It is compared with version 2 (the first Qwen plus the blank step). It is kept only if accuracy rises with the whole 95% interval
  above zero, and AURC does not get worse.
"""
import json
import math
import random

import torch
from torch import nn

from src.official import FIELDS, normalise

RANK, STRENGTH = 16, 2.0          # size of a correction, and how strongly it counts
RATE, EPOCHS, BATCH = 1e-4, 3, 4  # step size, passes over the receipts, receipts per step
LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj")
ORDER = ("total", "subtotal", "tax", "cash", "change")           # the order the submitted prompt asks for


# ---------- what Qwen should answer ----------
def printed(gt_parse, field):
    """The label as it is printed. src.official.label picks the same one, but keeps only its digits."""
    group, key = FIELDS[field]
    g = gt_parse.get(group) or {}
    if isinstance(g, list):
        g = next((x for x in reversed(g) if key in x), {})
    v = g.get(key)
    if isinstance(v, list):
        v = v[-1] if v else ""
    return str(v).strip() if normalise(v) else ""


def answer(gt_parse):
    return json.dumps({f: printed(gt_parse, f) for f in ORDER}, ensure_ascii=False)


# ---------- LoRA ----------
class Lora(nn.Module):
    """old(x) + STRENGTH * up(down(x)). 'up' starts at zero, so at first nothing changes."""

    def __init__(self, old):
        super().__init__()
        self.old = old
        put = {"device": old.weight.device, "dtype": torch.float32}
        self.down = nn.Parameter(torch.empty(RANK, old.in_features, **put))
        self.up = nn.Parameter(torch.zeros(old.out_features, RANK, **put))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x):
        extra = (x.float() @ self.down.T) @ self.up.T            # in float32: float16 is too coarse for learning
        return self.old(x) + (STRENGTH * extra).to(x.dtype)


def add_lora(model):
    """Put a correction on every attention layer of the language part. Returns {name: parameter} of what is trained."""
    for layer in model.model.language_model.layers:
        for name in LAYERS:
            setattr(layer.self_attn, name, Lora(getattr(layer.self_attn, name)))
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


# ---------- training ----------
def loss_of(dec, img, prompt, text):
    """How surprised Qwen is by the right answer. Only the answer counts, not the prompt."""
    x = dec.inputs(img, prompt)
    n = x["input_ids"].shape[1]
    end = dec.model.generation_config.eos_token_id
    ids = dec.tok(text, add_special_tokens=False)["input_ids"] + [end[0] if isinstance(end, list) else end]
    right = torch.tensor([ids], device=x["input_ids"].device)
    x["input_ids"] = torch.cat([x["input_ids"], right], 1)
    x["attention_mask"] = torch.cat([x["attention_mask"], torch.ones_like(right)], 1)
    x["mm_token_type_ids"] = torch.cat([x["mm_token_type_ids"], torch.zeros_like(right)], 1)
    core = dec.model.model
    pos, _ = core.get_rope_index(x["input_ids"], image_grid_thw=x["image_grid_thw"], video_grid_thw=None,
                                 attention_mask=x["attention_mask"], mm_token_type_ids=x["mm_token_type_ids"])
    hidden = core(**x, position_ids=pos, use_cache=False).last_hidden_state[0, n - 1:-1]       # each place predicts the next token
    return nn.functional.cross_entropy(dec.model.lm_head(hidden).float(), right[0])


def rate_at(step, steps):
    """Rises during the first tenth, then falls to zero."""
    warm = max(1, steps // 10)
    return RATE * min((step + 1) / warm, (steps - step) / max(1, steps - warm))


def train(dec, ids, example, prompt, seed, log=print):
    """Teach the corrections. example(i) gives (image, right answer). Returns the mean loss of every epoch."""
    model = dec.model
    weights = [p for p in model.parameters() if p.requires_grad]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})     # slower, but fits in 16 GB
    model.train()
    best = torch.optim.AdamW(weights, lr=RATE, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=next(model.parameters()).device.type == "cuda")
    rng, steps, step, skipped, means = random.Random(seed), EPOCHS * math.ceil(len(ids) / BATCH), 0, 0, []
    for epoch in range(EPOCHS):
        order, losses = rng.sample(ids, len(ids)), []
        for k in range(0, len(order), BATCH):
            some = order[k:k + BATCH]
            for i in some:
                img, text = example(i)
                loss = loss_of(dec, img, prompt, text)
                scaler.scale(loss / len(some)).backward()
                if torch.isfinite(loss):                         # one broken number must not spoil the average
                    losses.append(float(loss.detach()))
            for group in best.param_groups:
                group["lr"] = rate_at(step, steps)
            scaler.unscale_(best)
            size = nn.utils.clip_grad_norm_(weights, 1.0)
            skipped += not bool(torch.isfinite(size))            # the scaler leaves such a step out
            scaler.step(best)
            scaler.update()
            best.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                log(f"  step {step}/{steps}, loss {sum(losses[-40:]) / max(1, len(losses[-40:])):.4f}")
        means.append(sum(losses) / len(losses) if losses else math.inf)
        log(f"epoch {epoch + 1}: mean loss {means[-1]:.4f}, steps left out so far {skipped}")
    model.gradient_checkpointing_disable()
    model.eval()
    if not math.isfinite(means[-1]) or skipped > steps // 4:
        raise RuntimeError(f"Training failed: loss {means}, {skipped} of {steps} steps left out")
    return means

