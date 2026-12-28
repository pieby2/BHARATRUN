"""Indian tender dates. Keep exact source text separate from normalized display."""
from datetime import datetime
import re

DATE = re.compile(r'(?<!\d)(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/. ](?:\d{1,2}|[a-z]{3,9})[-/. ]\d{4})(?!\d)', re.I)
TIME = re.compile(r'^\s*[,(@-]?\s*(?:at\s*)?(\d{1,2})(?:[:.](\d{2})|(?=\s*(?:am|pm)\b))\s*(am|pm|hrs?|hours?)?\s*\)?\s*(IST)?',re.I)
LABEL = re.compile(r'\b(?:bid (?:submission )?deadline|submission deadline|original deadline|bid submission end date|closing date|last date (?:for|of) (?:submission of (?:the )?bids?|bid submission)|last date extended|deadline extended)\b',re.I)
OPEN = re.compile(r'\b(?:technical |financial )?bids?\s+(?:opening|will be opened|shall be opened)|\bopening (?:date|of bids)',re.I)

def day(value):
    value = re.sub(r'[/ .]', '-', value.strip())
    for fmt in ('%Y-%m-%d','%d-%m-%Y','%d-%b-%Y','%d-%B-%Y'):
        try:
            return datetime.strptime(value,fmt).date().isoformat()
        except ValueError:
            pass

def read_line(text):
    """Return None for unrelated text, empty string for an unresolved date."""
    s=' '.join(text.replace('**','').split())
    label=LABEL.search(s)
    if not label:
        return None
    tail=OPEN.split(s[label.start():])[0]
    matches=list(DATE.finditer(tail))
    if not matches:
        return '' if re.search(r'[:|]|\d|extended|withdrawn|cancel|defer|until',tail,re.I) else None
    if len(matches)>1 and not (len(matches)==2 and re.search(r'\bto\b',tail[matches[0].end():matches[1].start()],re.I)):
        return ''
    m=matches[-1]
    result=day(m[1])
    if not result:
        return ''
    rest=tail[m.end():]
    tm=TIME.match(rest)
    if tm:
        h,minute=int(tm[1]),int(tm[2] or 0)
        suffix=(tm[3] or '').lower()
        if suffix in ('am','pm'):
            if not 1<=h<=12:
                return ''
            h=h%12+12*(suffix=='pm')
        if h>23 or minute>59:
            return ''
        result+=f' {h:02}:{minute:02}'+(' IST' if tm[4] else '')
    elif re.search(r'\d|\b(?:am|pm|hrs)\b',rest,re.I):
        return ''
    return result

def timeline(pages):
    """Order explicit chains. Parallel changes require distinct, reliable issue dates."""
    from .procurement import linked, norm
    docs={}
    owners={}
    for p in pages:
        m=p.metadata
        ref=norm(m.ref_no)
        if not ref or p.parse_abstained or not m.is_readable:
            return []
        if owners.setdefault(ref,p.doc_id)!=p.doc_id:
            return []
        first=docs.setdefault(p.doc_id,p)
        if (norm(first.metadata.ref_no),norm(first.metadata.supersedes_ref))!=(ref,norm(m.supersedes_ref)):
            return []
    roots=[p for p in docs.values() if not p.metadata.supersedes_ref.strip()]
    if len(roots)!=1:
        return []
    ordered=roots[:]
    pending=[p for p in docs.values() if p not in roots]
    while pending:
        ready=[p for p in pending if any(linked(a,p) for a in ordered)]
        if not ready:
            return []
        if len(ready)>1:
            dates=[day(p.metadata.date) for p in ready]
            if None in dates or len(set(dates))!=len(dates):
                return []
            ready.sort(key=lambda p:day(p.metadata.date))
        nxt=ready[0]
        prev=day(ordered[-1].metadata.date)
        issued=day(nxt.metadata.date)
        if prev and issued and issued<prev:
            return []
        ordered.append(nxt)
        pending.remove(nxt)
    return [p.doc_id for p in ordered]
