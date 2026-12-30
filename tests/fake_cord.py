"""Made-up receipts in CORD's format, so every phase can be tested without a download."""
import json

import numpy as np
from PIL import Image, ImageDraw


def receipt(seed, service=False, hide_tax=False, card=False, rounding=0):
    r = np.random.default_rng(seed)
    items = [int(x) * 500 for x in r.integers(10, 120, r.integers(1, 5))]
    sub = sum(items)
    svc = round(sub * 0.05) if service else 0
    tax = round(sub * 0.1)
    total = sub + svc + tax + rounding
    cash = (total // 50000 + 1) * 50000
    f = "{:,}".format
    rows = [(f"ITEM {chr(65 + k)}", f(p), "menu.nm", "menu.price") for k, p in enumerate(items)]
    rows += [("SUBTOTAL", f(sub), "sub_total.subtotal_price", None)]
    if service:
        rows += [("SVC CHG", f(svc), "sub_total.service_price", None)]
    if rounding:
        rows += [("Rounding", f(rounding), "sub_total.etc", None)]
    rows += [("PB1 10%", f(tax), "sub_total.etc" if hide_tax else "sub_total.tax_price", None),
             ("GRAND TOTAL", "Rp. " + f(total), "total.total_price", None)]
    rows += [("KARTU", f(total), "total.creditcardprice", None)] if card else \
        [("TUNAI", f(cash), "total.cashprice", None), ("KEMBALI", f(cash - total), "total.changeprice", None)]
    img = Image.new("RGB", (400, 60 + 30 * len(rows)), "white")
    d = ImageDraw.Draw(img)
    lines, parse = [], {"menu": [], "sub_total": {}, "total": {}}

    def word(t, x, y, row, key):
        w = 7 * len(t)
        d.text((x, y), t, fill="black")
        return {"quad": {"x1": x, "y1": y, "x2": x + w, "y2": y, "x3": x + w, "y3": y + 14, "x4": x, "y4": y + 14},
                "is_key": int(key), "row_id": 1000 + row, "text": t}
    for k, (name, amount, cat, second) in enumerate(rows):
        y, x, names = 30 + 30 * k, 20, []
        for t in name.split():
            names.append(word(t, x, y, k, second is None))
            x += 7 * len(t) + 8
        price = word(amount, 300, y, k, False)
        if second:
            lines += [{"category": cat, "group_id": k, "words": names}, {"category": second, "group_id": k, "words": [price]}]
            parse["menu"].append({"nm": name, "price": amount})
        else:
            lines.append({"category": cat, "group_id": k, "words": names + [price]})
            g, key = cat.split(".")
            parse[g][key] = amount
    return {"image": img, "ground_truth": json.dumps({"gt_parse": parse, "meta": {"image_id": seed}, "valid_line": lines})}


def dataset(n, seed=0):
    out = [receipt(seed + i, service=i % 4 == 0, hide_tax=i % 10 == 3, card=i % 5 == 1) for i in range(n)]
    if n > 20:
        out[17] = out[5]                            # the same receipt twice
    return out
