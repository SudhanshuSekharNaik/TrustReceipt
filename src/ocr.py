"""Phase 4: read the receipt with an independent OCR and find each amount's printed name.

RapidOCR (Apache-2.0, runs on the CPU) finds words. The rest is ours: removing tilt, joining words into
lines, and deciding which field a line belongs to.
"""
import logging
import re

import numpy as np

from .official import normalise

# Names seen beside each field in part R, with spaces and dots removed: "SUB. TOTAL" -> "SUBTOTAL".
FIELD_NAMES = {
    "subtotal": r"SUBT|NETSALES|HARGAJUAL|DASARPENGENAAN|^ITEMS?$",
    "tax": r"TAX|(?<!PENGENAAN)PAJAK|PPN|^PB1?|VAT|^[PF]REST|GST",
    "total": r"(?<!SUB)TOTAL(?!ITEM|QTY|DISC|BAYAR)|^TL$|^TTL|GRAND|(?<!CHANGE)DUE$|JUMLAH",
    "cash": r"CASH(?!IER|BACK)|TUNAI|TENDER|(?<!TOTAL)BAYAR|PAID",
    "change": r"CHANGE(?!TO)|EMBALI|^CG$",
}
# Amounts that may stand between subtotal + tax and total, and how they can move it.
CHARGES = {
    "service": (r"SERV|SVC|^SC$", (+1,)),
    "discount": (r"DISC|DISKON|POTONGAN", (-1,)),
    "rounding": (r"ROUND|BULAT", (+1, -1)),
}
_NUMBER = re.compile(
    r"(?<![A-Za-z\d])(?:rp\.?|idr)?\s*-?(\d[\d.,]*)(?!\s*%)(?![A-Za-z\d.,])"        # 45,000 or Rp45.000, not PB1 or 10%
    r"|(?<=[A-Za-z:])(\d{1,3}(?:[.,]\d{3})+(?:[.,]\d\d)?)(?![\d%])", re.IGNORECASE)     # TOTAL45,000 read as one word
_engine = None


def run_ocr(img):
    """[[four corners, text, score], ...] for every word or phrase RapidOCR finds."""
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR
        _engine = RapidOCR()
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    found = _engine(np.asarray(img.convert("RGB"))[:, :, ::-1])
    if found.boxes is None or found.txts is None:
        return []
    return [[np.asarray(box, float).round(1).tolist(), text, round(float(score), 4)]
            for box, text, score in zip(found.boxes, found.txts, found.scores)]


def compact(name):
    """'Sub. Total' -> 'SUBTOTAL', 'PB1:' -> 'PB1'."""
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def fields_named(name):
    """Which of our fields a printed name stands for. 'PAY CASH CHANGE' stands for two."""
    key = compact(name)
    return {field for field, pattern in FIELD_NAMES.items() if re.search(pattern, key)}


def charge_named(name):
    """'service', 'discount', 'rounding' or None."""
    key = compact(name)
    return next((kind for kind, (pattern, _) in CHARGES.items() if re.search(pattern, key)), None)


def tilt(words):
    """Median slope in radians of words clearly wider than tall."""
    q = np.array([w[0] for w in words])
    along, down = q[:, 1] - q[:, 0], q[:, 3] - q[:, 0]
    wide = np.hypot(*along.T) > 1.5 * np.hypot(*down.T)
    return float(np.median(np.arctan2(along[:, 1], along[:, 0])[wide])) if wide.any() else 0.0


def amounts(words):
    """Every printed amount with the words to its left on the same line: [{n, name, score}]."""
    if not words:
        return []
    q = np.array([w[0] for w in words])
    angle = tilt(words)
    centre = q.mean(1)
    x = centre[:, 0] * np.cos(angle) + centre[:, 1] * np.sin(angle)       # rotate the page straight
    y = centre[:, 1] * np.cos(angle) - centre[:, 0] * np.sin(angle)
    height = np.median(np.hypot(*(q[:, 3] - q[:, 0]).T))

    result = []
    for i, (_, text, score) in enumerate(words):
        left = [j for j in np.argsort(x) if x[j] < x[i] and abs(y[j] - y[i]) < 0.6 * height]
        before = " ".join(words[j][1] for j in left)
        for m in _NUMBER.finditer(text):
            n = normalise(m.group(1) or m.group(2))
            if n:
                name = _NUMBER.sub(" ", f"{before} {text[:m.start()]}").strip()
                result.append({"n": n, "name": name, "score": score})
    return result
