"""Deterministic cross-document conflict detector over Patram-extracted metadata."""

from __future__ import annotations

import re

from .schemas import ConflictFinding, PageArtifact, RetrievedItem

_WORD_RE = re.compile(r"[a-z0-9]+")


def _norm_label(label: str) -> str:
    label = label.lower()
    if "bid submission" in label:
        return "bid submission deadline"
    if "annual turnover" in label:
        return "annual turnover"
    if "resolution" in label and ("deadline" in label or "sla" in label):
        return "resolution"
    tokens = [t for t in _WORD_RE.findall(label.lower()) if len(t) > 1]
    stop = {"revised", "updated", "new", "old", "per", "of", "the", "for", "and", "in"}
    core = [t for t in tokens if t not in stop]
    return " ".join(sorted(core or tokens))


def _norm_value(value: str) -> str:
    val = value.lower().strip()
    val = re.sub(r"[,\s]+", "", val)
    val = val.replace("rs.", "₹").replace("inr", "₹")
    return val.replace("at", "") if re.match(r"^\d{4}-", val) else val


def _label_overlap(lbl_a: str, lbl_b: str) -> float:
    sa = set(lbl_a.split())
    sb = set(lbl_b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def detect_conflicts(
    retrieved: list[RetrievedItem],
    page_map: dict[str, PageArtifact],
    query: str = "",
) -> list[ConflictFinding]:
    """Flag disagreeing key metrics or superseding circulars across retrieved pages."""
    findings: list[ConflictFinding] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    q_tokens = set(_WORD_RE.findall(query.lower()))

    items = [page_map[r.page_id] for r in retrieved if r.page_id in page_map]
    # Collect normalized (label, raw_label, value, doc_id, page_no, date, supersedes_ref).
    records: list[tuple[str, str, str, PageArtifact]] = []
    for p in items:
        for kn in p.metadata.key_numbers:
            raw_lbl = kn.get("label", "").strip()
            val = kn.get("value", "").strip()
            if raw_lbl and val:
                records.append((_norm_label(raw_lbl), raw_lbl, val, p))

    for i in range(len(records)):
        nl_a, raw_a, val_a, pa = records[i]
        for j in range(i + 1, len(records)):
            nl_b, raw_b, val_b, pb = records[j]
            from .procurement import linked
            if not (linked(pa,pb) or linked(pb,pa)):
                continue
            if _label_overlap(nl_a, nl_b) < 0.5:
                continue
            if _norm_value(val_a) == _norm_value(val_b):
                continue

            pair_key = tuple(sorted([f"{pa.doc_id}:{val_a}", f"{pb.doc_id}:{val_b}"])) + (nl_a,)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # A document link alone does not make every change relevant.
            terms = set(nl_a.split()) & set(nl_b.split())
            if q_tokens and not (terms - {"max", "min", "fee", "period", "date", "hp", "ac", "dc"}) & q_tokens:
                continue
            def capacity(text):
                match = re.search(r"(\d+(?:\.\d+)?)\s*hp\b", text.lower())
                return match.group(1) if match else None

            sizes = {capacity(t) for t in (raw_a, raw_b, query)} - {None}
            if len(sizes) > 1:
                continue
            # Repeated unqualified column names cannot identify a row.
            if any(len({entry["value"] for entry in page.metadata.key_numbers
                        if entry.get("label") == label}) > 1 and not page.metadata.supersedes_ref
                   for page, label in ((pa, raw_a), (pb, raw_b))):
                continue

            # Determine which document appears newer / superseding.
            hint = "Verify manually which document is authoritative."
            if pa.metadata.supersedes_ref and pb.metadata.ref_no and pa.metadata.supersedes_ref.lower() in pb.metadata.ref_no.lower():
                hint = f"{pa.doc_id} explicitly supersedes {pb.doc_id}."
            elif pb.metadata.supersedes_ref and pa.metadata.ref_no and pb.metadata.supersedes_ref.lower() in pa.metadata.ref_no.lower():
                hint = f"{pb.doc_id} explicitly supersedes {pa.doc_id}."
            elif pa.metadata.date and pb.metadata.date and pa.metadata.date != pb.metadata.date:
                newer = pa.doc_id if pa.metadata.date > pb.metadata.date else pb.doc_id
                hint = f"{newer} has a later document date. Confirm applicability manually."

            findings.append(
                ConflictFinding(
                    topic=raw_a if len(raw_a) <= len(raw_b) else raw_b,
                    doc_a=pa.doc_id,
                    page_a=pa.page_no,
                    date_a=pa.metadata.date,
                    value_a=val_a,
                    doc_b=pb.doc_id,
                    page_b=pb.page_no,
                    date_b=pb.metadata.date,
                    value_b=val_b,
                    resolution_hint=hint,
                )
            )
    return findings
