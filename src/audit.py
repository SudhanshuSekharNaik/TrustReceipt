"""Phase 1: measure the CORD train labels and images. Labels are read, never changed.

Sections: words on a receipt, missing and odd labels, arithmetic, images.
"""
import re
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

from .official import FIELDS, label, normalise

# Where CORD stores each of our five fields, e.g. "tax" -> "sub_total.tax_price".
CATEGORY = {field: f"{group}.{key}" for field, (group, key) in FIELDS.items()}

# Extra amounts that may stand between subtotal and total. +1 is added, -1 is taken off.
ADJUSTMENTS = {
    "service": ("sub_total", "service_price", +1),
    "other charge": ("sub_total", "othersvc_price", +1),
    "discount": ("sub_total", "discount_price", -1),
}

# Names of extra amounts, from part R plus the Indonesian words for rounding and discount.
# The signs say how the amount can move the total: rounding may go either way.
CHARGE_NAMES = {
    r"\bSERV|\bSVC|\bSC\b": (+1,),
    r"\bDISC|DISKON|POTONGAN": (-1,),
    r"ROUND|BULAT": (+1, -1),
}

# First guess at the names printed beside each field. Phase 4 replaces it using part R.
NAME_PATTERN = {
    "subtotal": r"SUB\s*-?\s*T",
    "tax": r"\bTAX|PAJAK|\bPPN|\bP\.?B\.?\s*[1I]\b|\bVAT\b|\bGST\b",
    "total": r"(?<!SUB)(?<!SUB )(?<!SUB-)(TOTAL|\bTTL\b|JUMLAH)(?!\s*(ITEM|QTY|DIS))",
    "cash": r"\bCASH(?!IER)|TUNAI|\bBAYAR|TENDER",
    "change": r"\bCHANGE|KEMBALI",
}

AMOUNT = re.compile(r"\W*(?:rp|idr)?[\s.:]*-?\d[\d.,]*[\s\-)]*(?:rp|idr)?\W*", re.IGNORECASE)
CURRENCY = re.compile(r"rp\.?|idr", re.IGNORECASE)


def check_schema(gts):
    """Stop with a clear message if CORD does not have the structure this code expects."""
    problems = Counter()
    for gt in gts:
        for key in ("gt_parse", "valid_line", "meta"):
            if key not in gt:
                problems[f"missing '{key}'"] += 1
        for line in gt.get("valid_line", []):
            if not {"category", "words"} <= set(line):
                problems["line without category or words"] += 1
            for word in line.get("words", []):
                if not {"quad", "is_key", "row_id", "text"} <= set(word):
                    problems["word without quad, is_key, row_id or text"] += 1
    if problems:
        raise ValueError(f"Unexpected CORD structure: {dict(problems)}")
    return True


# ---------------------------------------------------------------- words on a receipt

def is_amount(text):
    """True for '45,000', 'Rp. 45.000' and '-5,000'. False for 'PB1', '10%' and '2x'."""
    return "%" not in text and AMOUNT.fullmatch(text) is not None


def is_name(text):
    """True for words such as 'TOTAL' or 'PB1'. False for amounts and currency signs."""
    has_letter = re.search(r"[A-Za-z]", text) is not None
    return has_letter and not is_amount(text) and CURRENCY.fullmatch(text) is None


def category(line):
    """CORD's name for a line. Its README also writes 'subtotal.' for 'sub_total.'."""
    return re.sub(r"^subtotal\.", "sub_total.", line["category"])


def corners(word):
    """The four corners of a word: top-left, top-right, bottom-right, bottom-left."""
    quad = word["quad"]
    return np.array([[quad[f"x{k}"], quad[f"y{k}"]] for k in (1, 2, 3, 4)], float)


def all_words(gt):
    """Every annotated word with the category of its line."""
    for line in gt["valid_line"]:
        for word in line["words"]:
            yield word, category(line)


def printed_rows(gt):
    """Annotated words joined into printed rows, read from left to right."""
    rows = defaultdict(list)
    for word, cat in all_words(gt):
        x = corners(word)[:, 0].mean()
        rows[word["row_id"]].append((x, str(word["text"]), cat))

    result = []
    for words in rows.values():
        words.sort(key=lambda word: word[0])
        texts = [text for _, text, _ in words]
        amounts = [normalise(text) for text in texts if is_amount(text)]
        result.append({
            "text": " ".join(texts),
            "name": " ".join(text for text in texts if is_name(text)).upper(),
            "amounts": [amount for amount in amounts if amount],
            "categories": sorted({cat for _, _, cat in words}),
        })
    return result


def line_names(gts, ids):
    """How often each name is printed beside each field. Use part R only: these become rules."""
    wanted = list(CATEGORY.values())
    wanted += [f"{group}.{key}" for group, key, _ in ADJUSTMENTS.values()]
    wanted += ["total.creditcardprice", "total.emoneyprice"]

    names = {cat: Counter() for cat in wanted}
    for i in ids:
        for row in printed_rows(gts[i]):
            for cat in row["categories"]:
                if cat in names and row["name"]:
                    names[cat][row["name"]] += 1
    return names


# ---------------------------------------------------------------- missing and odd labels

def raw_value(gt_parse, group, key):
    """The published text of a value, picked the same way the official label() picks it."""
    block = gt_parse.get(group) or {}
    if isinstance(block, list):
        block = next((part for part in reversed(block) if key in part), {})
    value = block.get(key)
    if isinstance(value, list):
        return value[-1] if value else ""
    return value


def missing_table(labs):
    """For each field: how many receipts have it, and how many do not."""
    table = {}
    for field in FIELDS:
        present = sum(lab[field] != "" for lab in labs)
        missing = len(labs) - present
        table[field] = {"present": present, "missing": missing, "missing_pct": 100 * missing / len(labs)}
    return table


def repeated_keys(gts):
    """Receipts that give a field more than once. The official code scores the last one."""
    found = defaultdict(list)
    for i, gt in enumerate(gts):
        for field, (group, key) in FIELDS.items():
            block = gt["gt_parse"].get(group)
            times = 0
            if isinstance(block, list):
                times = sum(key in part for part in block if isinstance(part, dict))
            elif isinstance(block, dict) and isinstance(block.get(key), list):
                times = len(block[key])
            if times > 1:
                found[field].append(i)
    return dict(found)


def amount_format(value):
    """The shape of an amount: 'Rp. 45,000' -> 'Rp. 99,999'."""
    return re.sub(r"\d", "9", str(value).strip())


def loses_ending(value):
    """True if normalise() drops the last two digits, as in '60.000,00'."""
    digits = re.sub(r"[^\d.,]", "", str(value)).strip(".,")
    return re.search(r"[.,]\d{2}$", digits) is not None


def format_table(gts):
    """How amounts are written, and every value that loses a two-digit ending."""
    shapes = {field: Counter() for field in FIELDS}
    cut = []
    for i, gt in enumerate(gts):
        for field, (group, key) in FIELDS.items():
            value = raw_value(gt["gt_parse"], group, key)
            if value in (None, ""):
                continue
            shapes[field][amount_format(value)] += 1
            if loses_ending(value):
                cut.append({"receipt": i, "field": field, "raw": str(value), "normalised": normalise(value)})
    return shapes, cut


def incomplete_labels(gts, labs):
    """Blank labels where a row with that name has an amount. Leads to check, not verdicts."""
    leads = []
    for i, (gt, lab) in enumerate(zip(gts, labs)):
        blank_fields = [field for field in FIELDS if lab[field] == ""]
        for row in printed_rows(gt):
            has_money = any(len(amount) >= 3 for amount in row["amounts"])
            for field in blank_fields:
                if has_money and re.search(NAME_PATTERN[field], row["name"]):
                    leads.append({"receipt": i, "field": field, "row": row["text"], "labelled_as": row["categories"]})
    return leads


def printed_amounts(gt):
    """Every annotated amount on the receipt, repeats included."""
    return [amount for row in printed_rows(gt) for amount in row["amounts"]]


def times_printed(gts, labs):
    """How many printed amounts equal each labelled value: the m in support = 1/m."""
    table = {field: Counter() for field in FIELDS}
    for gt, lab in zip(gts, labs):
        printed = Counter(printed_amounts(gt))
        for field in FIELDS:
            if lab[field]:
                table[field][printed[lab[field]]] += 1
    return table


# ---------------------------------------------------------------- arithmetic

def adjustments(gt):
    """Labelled charges (positive) and discounts (negative) on this receipt."""
    found = {}
    for name, (group, key, sign) in ADJUSTMENTS.items():
        amount = normalise(raw_value(gt["gt_parse"], group, key))
        if amount:
            found[name] = sign * int(amount)
    return found


def bill_status(gt):
    """Does subtotal + tax reach total? Returns (answer, gap)."""
    subtotal, tax, total = (label(gt["gt_parse"], field) for field in ("subtotal", "tax", "total"))
    if not subtotal or not total:
        return "untestable", None

    gap = int(total) - int(subtotal) - int(tax or 0)
    if gap == 0:
        return "adds up", gap

    extra = adjustments(gt)
    for name, amount in extra.items():
        if gap == amount:
            return f"adds up with {name}", gap
    if len(extra) > 1 and gap == sum(extra.values()):
        return "adds up with several", gap
    return "does not add up", gap


def payment_status(lab):
    """Does cash - total equal change? Returns (answer, gap)."""
    if not (lab["cash"] and lab["total"] and lab["change"]):
        return "untestable", None
    gap = int(lab["cash"]) - int(lab["total"]) - int(lab["change"])
    return ("adds up" if gap == 0 else "does not add up"), gap


def rescue_rates(gts, labs):
    """Put every wrong printed amount in place of total. How often does each rule still say 'adds up'?

    Loose rule: the gap may be any printed amount. Named rule: it must be a labelled charge or discount.
    """
    tried = loose = named = 0
    for gt, lab in zip(gts, labs):
        if not lab["subtotal"] or not lab["total"]:
            continue
        subtotal, tax, total = int(lab["subtotal"]), int(lab["tax"] or 0), int(lab["total"])
        printed = {int(amount) for amount in printed_amounts(gt)}
        labelled = set(adjustments(gt).values())
        for wrong_total in printed - {total}:
            gap = wrong_total - subtotal - tax
            unrelated = printed - {subtotal, tax, wrong_total}
            tried += 1
            loose += gap == 0 or abs(gap) in unrelated
            named += gap == 0 or gap in labelled
    return {"wrong_totals_tried": tried, "loose_rule_accepts": loose, "named_rule_accepts": named}


def named_charges(gt):
    """Rows named as a service charge, discount or rounding: [(name, signs, amount)]."""
    found = []
    for row in printed_rows(gt):
        if set(row["categories"]) & set(CATEGORY.values()) or not row["amounts"]:
            continue                                   # one of our five fields, or nothing to add
        for pattern, signs in CHARGE_NAMES.items():
            if re.search(pattern, row["name"]):
                found.append((row["name"], signs, int(row["amounts"][-1])))
                break
    return found


def possible_sums(charges):
    """Every total that some of the charges can make. No charges gives {0}."""
    sums = {0}
    for _, signs, amount in charges:
        sums |= {before + sign * amount for before in sums for sign in signs}
    return sums


def compare_bill_rules(gts, labs):
    """Compare rules for the gap between subtotal + tax and total.

    'right' = share of true bills that add up. 'fooled' = share of wrong totals that also add up.
    'within 5' and 'within 50' also accept a leftover of that many rupiah, for unprinted rounding.
    """
    # rule name -> (which charges may fill the gap, leftover allowed)
    rules = {
        "no charge": ("none", 0),
        "one named charge": ("one", 0),
        "any named charges": ("any", 0),
        "any, within 5": ("any", 5),
        "any, within 50": ("any", 50),
    }
    right, fooled = Counter(), Counter()
    bills = wrongs = 0
    unexplained = []

    def fits(gap, sums, leftover):
        return any(abs(gap - amount) <= leftover for amount in sums)

    for i, (gt, lab) in enumerate(zip(gts, labs)):
        if not lab["subtotal"] or not lab["total"]:
            continue
        charges = named_charges(gt)
        sums = {
            "none": {0},
            "one": {0} | {sign * amount for _, signs, amount in charges for sign in signs},
            "any": possible_sums(charges),
        }
        base, total = int(lab["subtotal"]) + int(lab["tax"] or 0), int(lab["total"])
        wrong_totals = {int(amount) for amount in printed_amounts(gt)} - {total}
        bills += 1
        wrongs += len(wrong_totals)
        for rule, (which, leftover) in rules.items():
            right[rule] += fits(total - base, sums[which], leftover)
            fooled[rule] += sum(fits(wrong - base, sums[which], leftover) for wrong in wrong_totals)
        if not fits(total - base, sums["any"], 0):
            unexplained.append((i, total - base))

    table = {rule: {"right": right[rule] / max(bills, 1), "fooled": fooled[rule] / max(wrongs, 1)} for rule in rules}
    return table, unexplained


# ---------------------------------------------------------------- images

def image_stats(img):
    """Size, brightness (0 to 255), contrast and sharpness.

    Sharpness is the variance of the Laplacian at a fixed width, so receipts can be compared.
    """
    width, height = img.size
    small = img.convert("L").resize((800, max(3, round(800 * height / width))))
    grey = np.asarray(small, float)
    centre = grey[1:-1, 1:-1]
    neighbours = grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
    return {
        "width": width,
        "height": height,
        "brightness": float(grey.mean()),
        "contrast": float(grey.std()),
        "sharpness": float((neighbours - 4 * centre).var()),
    }


def tilt(gt):
    """Median slope in degrees of the words that are clearly wider than tall."""
    angles = []
    for word, _ in all_words(gt):
        top_left, top_right, _, bottom_left = corners(word)
        along, down = top_right - top_left, bottom_left - top_left
        if np.hypot(*along) > 1.5 * np.hypot(*down) > 0:
            angles.append(np.degrees(np.arctan2(along[1], along[0])))
    return float(np.median(angles)) if angles else None


def bad_boxes(gt, size):
    """How many word boxes are empty or lie outside the image."""
    width, height = size
    count = 0
    for word, _ in all_words(gt):
        x, y = corners(word).T
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))      # shoelace formula
        outside = x.max() <= 0 or y.max() <= 0 or x.min() >= width or y.min() >= height
        if area < 4 or outside:
            count += 1
    return count


def measure_images(train, gts, fingerprint, image_of):
    """All image measurements for every receipt."""
    result = []
    for i, gt in enumerate(gts):
        img = image_of(train[i])
        result.append({
            **image_stats(img),
            "tilt": tilt(gt),
            "bad_boxes": bad_boxes(gt, img.size),
            "print": str(fingerprint(img)),
        })
        if (i + 1) % 100 == 0:
            print(i + 1, "images measured")
    return result


def draw_words(img, gt, width=700):
    """The receipt with word boxes drawn: blue for our five fields, grey for the rest."""
    scale = width / img.width
    img = img.resize((width, round(img.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    for word, cat in all_words(gt):
        ours = cat in CATEGORY.values()
        box = [tuple(point) for point in corners(word) * scale]
        draw.polygon(box, outline="#257de0" if ours else "#666666", width=3 if ours else 1)
    return img
