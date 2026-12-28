"""Conservative lookups in simple Markdown tables. Never invent a cell or citation."""
import re


def rows(markdown):
    lines = markdown.splitlines()
    def cells(line):
        return [s.strip() for s in line.strip().strip("|").split("|")]
    for i, line in enumerate(lines[1:], 1):
        if "|" not in line or not all(re.fullmatch(r":?-{3,}:?", x) for x in cells(line)):
            continue
        header = cells(lines[i-1])
        if len(header) != len(cells(line)) or len(header) < 2:
            continue
        for raw in lines[i+1:]:
            if "|" not in raw:
                break
            values = cells(raw)
            if len(values) == len(header) and all(values) and all(header):
                yield header, values, raw.strip()


def lookup(query, pages):
    """Only resolve explicit, single-row quantity/price lookups with an exact row key."""
    q = query.casefold()
    if not re.search(r"\b(quantity|qty)\b", q) or "unit ceiling cost" not in q:
        return
    if re.search(r"\b(total|difference|compare|revised|latest|after|before|except|not|emd|warranty|security|combined)\b", q):
        return
    refs = re.findall(r"\b[a-z0-9]+(?:[-/][a-z0-9]+){2,}\b", q)
    hits = []
    for page in pages:
        if page.parse_abstained or any(ref != page.metadata.ref_no.strip().casefold() for ref in refs):
            continue
        for header, values, raw in rows(page.markdown):
            key = values[0].casefold()
            if len(key) < 4 or not re.search(r"(?<![\w.])"+re.escape(key)+r"(?!\w)", q):
                continue
            cols = [h.casefold() for h in header]
            qty = [i for i,h in enumerate(cols) if re.fullmatch(r"(qty|quantity)( \(units\))?", h)]
            if len(qty) != 1 or cols.count("unit ceiling cost") != 1:
                continue
            count, cost = values[qty[0]], values[cols.index("unit ceiling cost")]
            if re.fullmatch(r"[\d,]+", count) and re.fullmatch(r"(?:Rs\.?|INR|₹)?\s*\d[\d,]*(?:\.\d+)?", cost, re.I):
                hits.append((page, raw, f"{values[0]}: unit ceiling cost {cost}, quantity {count}."))
    if len(hits) == 1:
        return hits[0]


def relationships(pages):
    refs = {p.metadata.ref_no.strip().casefold(): p.metadata.ref_no.strip()
            for p in pages if p.metadata.ref_no.strip()}
    return sorted({(refs.get(p.metadata.supersedes_ref.strip().casefold(), p.metadata.supersedes_ref.strip()),
                    p.metadata.ref_no.strip() or p.doc_id)
                   for p in pages if p.metadata.supersedes_ref.strip()})
