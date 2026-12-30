"""Our own greedy decoder for a frozen vision-language model.

The library supplies the network. This file supplies the loop: positions, cache, choosing tokens, and recording
how sure the model was at every step. tests/test_phase2.py checks it against the library's generate().
"""
import math

import torch
from PIL import Image
from transformers import DynamicCache


def shrink(img, max_pixels):
    img = img.convert("RGB")
    w, h = img.size
    if w * h <= max_pixels:
        return img
    k = (max_pixels / (w * h)) ** 0.5
    return img.resize((max(32, int(w * k)), max(32, int(h * k))), Image.LANCZOS)


def load(cfg):
    """(model, processor) with frozen weights. The T4 has no native bfloat16, so half precision is float16."""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    cuda = torch.cuda.is_available()
    kw = {"revision": cfg["revision"], "dtype": torch.float16 if cuda else torch.bfloat16}
    if cuda:
        kw["device_map"] = {"": 0}
    if cfg["precision"] == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForImageTextToText.from_pretrained(cfg["model"], **kw).eval().requires_grad_(False)
    return model, AutoProcessor.from_pretrained(cfg["model"], revision=cfg["revision"])


class Decoder:
    def __init__(self, model, processor):
        self.model, self.proc, self.tok = model, processor, processor.tokenizer
        eos = model.generation_config.eos_token_id
        self.stop = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}
        self.stop.discard(None)
        self._classes = None

    # ---------- prompt ----------
    def inputs(self, img, prompt):
        msg = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        return self.proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True,
                                             return_tensors="pt").to(self.model.device)

    # ---------- network ----------
    def _start(self, x):
        """Read image and prompt. Returns the state needed to continue one token at a time."""
        core = self.model.model
        # Image tokens get (time, row, column) positions. Text after them continues from a shifted count.
        pos, shift = core.get_rope_index(x["input_ids"], image_grid_thw=x["image_grid_thw"], video_grid_thw=None,
                                         attention_mask=x["attention_mask"], mm_token_type_ids=x["mm_token_type_ids"])
        cache = DynamicCache(config=self.model.config.get_text_config())
        h = core(**x, position_ids=pos, cache=cache, use_cache=True).last_hidden_state[0, -1]
        return {"cache": cache, "shift": int(shift.view(-1)[0]), "hidden": h}

    def _advance(self, st, token):
        n = st["cache"].get_seq_length()
        ids = torch.tensor([[token]], device=self.model.device)
        pos = torch.full((3, 1, 1), n + st["shift"], device=self.model.device)
        st["hidden"] = self.model.model(input_ids=ids, position_ids=pos, cache=st["cache"], use_cache=True).last_hidden_state[0, -1]

    def _logprobs(self, hidden):
        z = self.model.lm_head(hidden[None])[0].float()
        if not torch.isfinite(z).all():
            raise FloatingPointError("The model produced non-finite numbers. Lower max_pixels, or set precision: 4bit.")
        return torch.log_softmax(z.double(), -1)      # double: 0.9999 and 0.99999 must stay different

    # ---------- blank or value ----------
    def _token_classes(self, size):
        """Sort the vocabulary by what each token would mean right after a field's colon, and after an opening quote."""
        if self._classes is None:
            t = [s.lstrip(" \n\t") for s in self.tok.batch_decode([[i] for i in range(size)])]
            dev = self.model.device
            mask = lambda f: torch.tensor([f(s) for s in t], device=dev)
            self._classes = {
                "blank": mask(lambda s: s.startswith('""') or s.startswith("null")),
                "open": mask(lambda s: s == '"'),
                "value": mask(lambda s: (s[:1] == '"' and len(s) > 1 and s[1] != '"') or s[:1].isdigit()),
                "closes": mask(lambda s: s.startswith('"'))}
            self.open_id = max((i for i, s in enumerate(t) if s == '"'),
                               key=lambda i: self.tok.decode([i]) == ' "')      # the usual form is space + quote
        return self._classes

    def _blank_share(self, lp, st, chosen):
        """P(blank) / (P(blank) + P(value)) at the point where the model decides.

        The opening quote alone decides nothing, so its probability is divided by looking one step further.
        """
        c, p = self._token_classes(len(lp)), lp.exp()
        blank, value, opened = (float(p[c[k]].sum()) for k in ("blank", "value", "open"))
        if opened > 0:
            step = chosen if bool(c["open"][chosen]) else self.open_id
            keep = st["hidden"]
            self._advance(st, step)
            q = float(self._logprobs(st["hidden"]).exp()[c["closes"]].sum())
            st["cache"].crop(-1)                       # undo the look-ahead
            st["hidden"] = keep
            blank, value = blank + opened * q, value + opened * (1 - q)
        return blank / (blank + value) if blank + value > 0 else None

    # ---------- loop ----------
    @torch.inference_mode()
    def run(self, img, prompt, max_new, decide_after=None):
        """Greedy decoding.

        decide_after: {name: compiled pattern}. When the text so far matches at its end, the next token decides
        between blank and value for that name, and the share is recorded.
        """
        st = self._start(self.inputs(img, prompt))
        ids, steps, hidden, shares, text, finished = [], [], [], {}, "", False
        for _ in range(max_new):
            lp = self._logprobs(st["hidden"])
            top, idx = lp.topk(2)
            t = int(idx[0])
            if t in self.stop:
                finished = True
                break
            for name, pat in (decide_after or {}).items():
                if pat.search(text):                   # overwritten if the model only wrote a space
                    shares[name] = self._blank_share(lp, st, t)
            hidden.append(st["hidden"].float().cpu())
            ids.append(t)
            new = self.tok.decode(ids, skip_special_tokens=True)
            steps.append({"id": t, "start": len(text), "end": len(new), "lp": float(top[0]), "lp2": float(top[1])})
            text = new
            self._advance(st, t)
        return {"text": text, "steps": steps, "finished": finished, "blank_share": shares, "hidden": hidden}


def value_span_stats(steps, start, end):
    """Probabilities of the tokens that wrote text[start:end]."""
    s = [x for x in steps if x["start"] < end and x["end"] > start]
    if not s:
        return None
    lps = [x["lp"] for x in s]
    return {"lp_first": lps[0], "lp_mean": math.fsum(lps) / len(lps), "lp_min": min(lps),
            "lp_margin": s[0]["lp"] - s[0]["lp2"], "tokens": len(lps)}
