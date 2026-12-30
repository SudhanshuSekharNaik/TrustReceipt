"""Code supplied in the Yavar Labs brief. Logic unchanged; do not edit."""
import io
import re

import numpy as np
from PIL import Image

FIELDS = {"subtotal": ("sub_total", "subtotal_price"), "tax": ("sub_total", "tax_price"),
          "total": ("total", "total_price"), "cash": ("total", "cashprice"),
          "change": ("total", "changeprice")}


def stress(img):
    """Same receipt, worse photo: half resolution, 3 degree tilt, JPEG quality 30."""
    img = img.convert("RGB")
    w, h = img.size
    img = img.resize((max(1, w // 2), max(1, h // 2))).resize((w, h))
    img = img.rotate(3, expand=True, fillcolor=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=30)
    return Image.open(io.BytesIO(buf.getvalue()))


def normalise(v):
    """'Rp. 111,000' -> '111000', '60.000,00' -> '60000', missing -> ''"""
    if isinstance(v, list):
        v = v[-1] if v else ""
    s = re.sub(r"[^\d.,]", "", str(v or "")).strip(".,")
    s = re.sub(r"[.,]\d{2}$", "", s)
    return re.sub(r"[.,]", "", s)


def label(gt_parse, field):
    group, key = FIELDS[field]
    g = gt_parse.get(group) or {}
    if isinstance(g, list):
        g = next((x for x in reversed(g) if key in x), {})
    return normalise(g.get(key))


def aurc(conf, correct):
    """Mean error rate over every coverage level. Lower is better."""
    order = np.argsort(-np.asarray(conf), kind="stable")
    err = 1 - np.asarray(correct, float)[order]
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def at_threshold(conf, correct, t):
    """Coverage and error rate of the answers accepted at threshold t."""
    keep = np.asarray(conf) >= t
    err = 1 - np.asarray(correct, float)
    return float(keep.mean()), float(err[keep].mean()) if keep.any() else 0.0
