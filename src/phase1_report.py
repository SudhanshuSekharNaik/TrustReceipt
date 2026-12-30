"""Write the Phase 1 findings as markdown. The numbers are filled in; the conclusions are yours."""
from collections import Counter

from .official import FIELDS

PLACEHOLDER = "_Your conclusion:_"


def table(header, rows):
    """A markdown table as a list of lines."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |")
    return lines + [""]


def missing_section(missing):
    rows = [(field, m["present"], m["missing"], f"{m['missing_pct']:.1f}%") for field, m in missing.items()]
    return ["## Missing fields", "", *table(["Field", "Present", "Missing", "Missing %"], rows), PLACEHOLDER, ""]


def arithmetic_section(bill, payment, rescue):
    rows = [("bill", answer, n) for answer, n in Counter(bill).most_common()]
    rows += [("payment", answer, n) for answer, n in Counter(payment).most_common()]
    tried = max(rescue["wrong_totals_tried"], 1)
    loose = 100 * rescue["loose_rule_accepts"] / tried
    named = 100 * rescue["named_rule_accepts"] / tried
    return ["## Do the labels add up?", "", *table(["Sum", "Answer", "Receipts"], rows),
            f"We put {rescue['wrong_totals_tried']} wrong totals into the bill sum. Accepting any printed amount as the gap "
            f"passed {loose:.1f}% of them. Requiring a labelled charge passed {named:.1f}%.", "", PLACEHOLDER, ""]


def label_section(incomplete, repeated, cut, times):
    by_field = dict(Counter(lead["field"] for lead in incomplete))
    repeats = {field: len(ids) for field, ids in repeated.items()}
    not_found = {field: counts.get("0", 0) for field, counts in times.items()}
    rows = [(lead["receipt"], lead["field"], lead["row"], ", ".join(lead["labelled_as"])) for lead in incomplete[:20]]
    return ["## Label problems (leads to check by eye)", "",
            f"- Blank label, but a row with that name has an amount: {len(incomplete)} cases, {by_field}",
            f"- Field given more than once, last one scored: {repeats}",
            f"- Values that lose a two-digit ending in the official code: {len(cut)}",
            f"- Labelled value not among the printed amounts: {not_found}", "",
            *table(["Receipt", "Field", "Printed row", "Labelled as"], rows), PLACEHOLDER, ""]


def split_section(parts, pairs, largest_group):
    rows = [(name, part["n"], *(f"{part['missing'][field]:.0f}%" for field in FIELDS)) for name, part in parts.items()]
    return ["## Split", "",
            f"{len(pairs)} look-alike pairs, largest group {largest_group}. Each group stays in one part.", "",
            *table(["Part", "Receipts", *(f"{field} missing" for field in FIELDS)], rows)]


def names_section(line_names):
    rows = [(cat, ", ".join(f"{name} ({n})" for name, n in names) or "none") for cat, names in line_names.items()]
    return ["## Names printed beside each field, part R", "", *table(["CORD category", "Names"], rows)]


def write(f):
    """The whole report from the findings dictionary."""
    lines = ["# Phase 1: what the CORD train split looks like", "",
             f"800 train receipts, dataset revision `{f['revision'][:8]}`. Test was not opened.", ""]
    lines += missing_section(f["missing"])
    lines += arithmetic_section(f["bill"], f["payment"], f["rescue"])
    lines += label_section(f["incomplete"], f["repeated"], f["cut_endings"], f["times_printed"])
    lines += split_section(f["parts"], f["pairs"], f["largest_group"])
    lines += names_section(f["line_names"])
    return "\n".join(lines)


def save(findings, path):
    """Save the report, but never overwrite conclusions you have written."""
    if path.exists() and path.read_text().count(PLACEHOLDER) < 3:
        print("Your write-up is kept. Delete the file first if you want a fresh one.")
    else:
        path.write_text(write(findings))
    return path.read_text()
