"""Version-aware procurement facts from Patram Markdown. No question labels are used."""
import re
from collections import defaultdict
from dataclasses import dataclass
from .deadlines import read_line, timeline, day
from .evidence import rows
from .schemas import AnswerResult, ConflictFinding

def norm(s):
    return " ".join(s.casefold().split())

def linked(old, new):
    a,b = old.metadata,new.metadata
    issuer = lambda m: norm(m.issuing_body.split("—")[0])
    parent=norm(b.supersedes_ref)
    reference=norm(a.ref_no)
    dated=re.fullmatch(re.escape(reference)+r" dated (\d{4}-\d{2}-\d{2})",parent) if reference else None
    exact=reference==parent or bool(dated and day(a.date)==day(dated[1]) and day(dated[1]))
    return (old.doc_id != new.doc_id and bool(reference)
            and exact
            and norm(a.ref_no)!=norm(b.ref_no)
            and (not issuer(a) or not issuer(b) or issuer(a)==issuer(b)))

def scope(query, pages):
    """Return only explicitly identified families. Reject collisions and unknown IDs."""
    refs = defaultdict(set)
    for p in pages:
        if norm(p.metadata.ref_no):
            refs[norm(p.metadata.ref_no)].add(p.doc_id)
    mentioned = {k for k in refs if re.search(r'(?<![\w/-])'+re.escape(k)+r'(?![\w/-])',norm(query))}
    codes = re.findall(r'(?<![\w/-])[a-z][\w]*(?:[-/][\w]+){2,}(?![\w/-])',norm(query))
    if any(any(c.isdigit() for c in k) and k not in refs for k in codes):
        return []
    if not mentioned:
        return pages
    if any(len(refs[k])!=1 for k in mentioned):
        return []
    ids=set.union(*(refs[k] for k in mentioned))
    seed=next(iter(ids))
    family={seed}
    edges=[(a.doc_id,b.doc_id) for b in pages if b.metadata.supersedes_ref
           for a in pages if linked(a,b) and len(refs[norm(a.metadata.ref_no)])==1]
    while True:
        before=len(family)
        for a,b in edges:
            if a in family or b in family:
                family.update((a,b))
        if len(family)==before:
            break
    return [p for p in pages if p.doc_id in family] if ids<=family else []

@dataclass
class Fact:
    field: str
    size: str
    value: str
    page: object
    quote: str

def deadline_entries(page):
    """Read explicit original/revised deadline tables alongside ordinary paragraphs."""
    table={}
    for headers,values,raw in rows(page.markdown):
        hs=[norm(h) for h in headers]
        if norm(values[0]) not in ("bid submission deadline","submission deadline","bid deadline"):
            continue
        if not page.metadata.supersedes_ref or hs.count("original value")!=1 or hs.count("revised value")!=1:
            continue
        old=read_line("Bid deadline: "+values[hs.index("original value")])
        new=read_line("Bid deadline: "+values[hs.index("revised value")])
        authority_ok="authority ref" not in hs or norm(values[hs.index("authority ref")])==norm(page.metadata.ref_no)
        table[raw]=new if old and new and authority_ok else ""
    for line in page.markdown.splitlines():
        clean=line.strip()
        if re.fullmatch(r"#+\s*(?:\d+\.\s*)?bid submission deadline extended",clean,re.I):
            continue
        value=table[clean] if clean in table else read_line(clean)
        yield line,value

def facts(page):
    if page.parse_abstained or not page.metadata.is_readable:
        return
    for line,date in deadline_entries(page):
        if date:
            yield Fact("deadline","",date,page,line.strip())
    for line in page.markdown.splitlines():
        clean=line.strip().replace("**","")
        fee=re.fullmatch(r'(?:revised |updated )?(?:EMD|bid security) for (\d+(?:\.\d+)?)\s*HP\s*:\s*((?:INR|Rs\.?|₹)?\s*[\d,]+)',clean,re.I)
        if fee:
            yield Fact("emd",fee[1],fee[2],page,line.strip())
    for headers,values,raw in rows(page.markdown):
        key=norm(values[0])
        hp=re.match(r'^(\d+(?:\.\d+)?)\s*hp\b',key)
        if hp:
            size=hp[1]
        elif "hp" in norm(headers[0]) and re.fullmatch(r'\d+(?:\.\d+)?',key):
            size=key
        else:
            continue
        if page.metadata.supersedes_ref and re.search(r"\bemd\b|bid security",key):
            for h,v in zip(headers[1:],values[1:]):
                if norm(h) in ("new value","revised value","updated value"):
                    yield Fact("emd",size,v,page,raw)
            continue
        for h,v in zip(headers[1:],values[1:]):
            h=norm(h)
            if re.fullmatch(r'(?:qty\.?|quantity|units|count)(?: \(units\))?',h):
                field="quantity"
            elif re.fullmatch(r'(?:emd|bid security|earnest money deposit)(?: \((?:emd|inr|rs)\))?',h):
                field="emd"
            elif re.fullmatch(r'unit (?:ceiling cost|price|cost|rate)(?: \(inr\))?',h):
                field="cost"
            else:
                continue
            if re.fullmatch(r'(?:INR|Rs\.?|₹)?\s*\d[\d,]*(?:\.\d+)?',v,re.I):
                yield Fact(field,size,("INR " if "inr" in h and v[0].isdigit() else "")+v,page,raw)

def resolve(query, hits, page_map):
    from .qa import _verify_citations
    q=norm(query)
    fields=[k for k,pattern in [('deadline',r'deadline|closing date|last date|submission end date|अंतिम तिथि'),
        ('quantity',r'quantity|\bqty\b|संख्या'),('emd',r'\bemd\b|bid security|earnest money'),
        ('cost',r'unit (?:price|cost|rate|ceiling cost)')] if re.search(pattern,q)]
    if 'deadline' in fields:
        residual=re.sub(r"(?:original|old) and (?:revised|new|latest|current)", "comparison",q)
        residual=re.sub(r"(?<!\w)[a-z0-9]+(?:[-/][a-z0-9]+)+(?!\w)", "ref",residual)
        residual=residual.replace("ref and ref","refs")
        if len(fields)>1 or re.search(r"\b(and|also|plus|opening|experience|eligibility|turnover|validity|as of|except|not)\b|[&;]| और ",residual):
            return AnswerResult(query,"ABSTAIN","Ask for the submission deadline separately from other conditions.",
                                retrieved_pages=hits,mode="b7_scoped",evidence_method="review")
    if len(fields)!=1 or re.search(r'\b(total|sum|difference|increase|decrease|percent|as of|except|not|warranty|turnover|eligibility|validity)\b',q):
        return
    field=fields[0]
    sizes=set(re.findall(r'(?<![\d.])(\d+(?:\.\d+)?)\s*hp\b',q))
    if len(sizes)!=(0 if field=='deadline' else 1):
        return
    size=next(iter(sizes),'')
    original=bool(re.search(r'\b(original|old|initial|before amendments)\b|मूल',q))
    revised=bool(re.search(r'\b(revised|latest|updated|current|new)\b|संशोधित',q))
    compare=original and revised or bool(re.search(r'\b(compare|versus|vs|changed)\b',q))
    def abstain():
        return AnswerResult(query,"ABSTAIN","No unique, verified version for this request.",retrieved_pages=hits,mode="b7_scoped",evidence_method="review")
    pages=scope(query,list(page_map.values()))
    ids={h.page_id for h in hits}
    if not pages:
        return abstain()
    candidates=[f for p in pages for f in facts(p) if (f.field,f.size)==(field,size)]
    if field=="deadline" and original and not compare:
        if any(value=="" for p in pages if not p.metadata.supersedes_ref
               for line,value in deadline_entries(p)):
            return abstain()
    if field=="deadline" and (not original or compare):
        order=timeline(pages)
        if not order:
            return abstain()
        versions=[]
        for doc in order:
            doc_pages=[p for p in pages if p.doc_id==doc]
            if any(value=="" or re.search(r"cancelled|withdrawn|postponed indefinitely",line,re.I)
                   for p in doc_pages for line,value in deadline_entries(p)):
                return abstain()
            found=[f for f in candidates if f.page.doc_id==doc]
            if len({f.value for f in found})!=1:
                return abstain()
            versions.append(found[0])
        candidates=versions[:1]+(versions[-1:] if len(versions)>1 else [])
    if not candidates:
        return abstain() if original or revised or compare else None
    old=[f for f in candidates if not f.page.metadata.supersedes_ref.strip()]
    new=[f for f in candidates if f.page.metadata.supersedes_ref.strip()]
    pair=False
    if compare or (not original and not revised and new):
        if len(old)!=1 or len(new)!=1 or (field!="deadline" and not linked(old[0].page,new[0].page)):
            return abstain()
        chosen=old+new
        pair=True
    elif revised:
        chosen=new
        if len(chosen)!=1 or not any(linked(p,chosen[0].page) for p in pages):
            return abstain()
        if any(linked(chosen[0].page,p) for p in pages):
            return abstain()
    else:
        chosen=old
        if len(old)!=1 or (not original and any(linked(old[0].page,p) for p in pages)):
            return abstain()
    if field=="deadline" and new and (pair or revised):
        ids_order=timeline(pages)
        if not ids_order or any(doc not in {page_map[h.page_id].doc_id for h in hits} for doc in ids_order):
            return abstain()
    if any(f.page.page_id not in ids for f in chosen):
        return abstain()
    raw=[dict(doc_id=f.page.doc_id,page_no=f.page.page_no,quote=f.quote) for f in chosen]
    cites=_verify_citations(raw,hits,page_map)
    if not all(c.verified_in_context for c in cites):
        return abstain()
    answer=" ".join(f"{'Revised' if f.page.metadata.supersedes_ref else 'Original'} {field}: {f.value}." for f in chosen)
    changes=[]
    if pair:
        a,b=chosen
        canonical=lambda v: re.sub(r'^(?:inr|rs\.?|₹)\s*','',norm(v).replace(',',''))
        if canonical(a.value)!=canonical(b.value):
            changes=[ConflictFinding(field,a.page.doc_id,a.page.page_no,a.page.metadata.date,a.value,
                     b.page.doc_id,b.page.page_no,b.page.metadata.date,b.value,"Explicit amendment reference. Check applicability.")]
    return AnswerResult(query,"CONFLICT" if changes else "ANSWERED",answer,cites,hits,
                        conflicts=changes,mode="b7_scoped",evidence_method="versioned lookup")

def report(pages):
    for p in pages:
        for f in facts(p):
            yield {"Reference": p.metadata.ref_no,"Amends":p.metadata.supersedes_ref,
                   "Issued":p.metadata.date,"Field":f.field,"HP":f.size,"Value":f.value,
                   "Document":p.doc_id,"Page":p.page_no,"Source":f.quote}

def impact(pages):
    """Summarize supported fields. Missing revisions never imply unchanged terms."""
    from .schemas import RetrievedItem
    hits=[RetrievedItem(p.page_id,p.doc_id,p.page_no,1.0) for p in pages]
    page_map={p.page_id:p for p in pages}
    items=[f for p in pages for f in facts(p)]
    for field,size in sorted({(f.field,f.size) for f in items}):
        label={"deadline":"bid deadline","cost":"unit price","quantity":"quantity","emd":"EMD"}[field]
        subject=label+(f" for {size} HP" if size else "")
        original=resolve("Original "+subject,hits,page_map)
        comparison=resolve("Compare original and revised "+subject,hits,page_map)
        old=original.answer.split(": ",1)[-1].rstrip(".") if original and original.status=="ANSWERED" else None
        changes=comparison.conflicts if comparison else []
        change=changes[0] if len(changes)==1 else None
        status="Review revision" if any(p.metadata.supersedes_ref for p in pages) else "Original only"
        revised=None
        if change:
            status="Changed"
            old,revised=change.value_a,change.value_b
        elif comparison and comparison.status=="ANSWERED" and len(comparison.citations)==2:
            status="Confirmed unchanged"
            revised=old
        if not old:
            status="Review sources"
        yield {"Condition":subject,"Original":old,"Revised":revised,"Status":status,
               "Sources":[{"document":f.page.doc_id,"page":f.page.page_no,"quote":f.quote}
                          for f in items if (f.field,f.size)==(field,size)]}
