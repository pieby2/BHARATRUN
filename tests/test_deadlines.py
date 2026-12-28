"""Regression and public-format examples. These exercise parsed text, not OCR."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sandarbh.deadlines import read_line
from sandarbh.schemas import PageArtifact,PageMetadata,RetrievedItem
from sandarbh.procurement import resolve

def page(i,text,parent='',issued=''):
    doc=f'Water-{i}'
    meta=PageMetadata(doc,1,ref_no=f'CITY-22/{i}',supersedes_ref=parent,date=issued)
    return PageArtifact(doc,doc,1,'',text,metadata=meta)

def ask(query,docs):
    hits=[RetrievedItem(p.page_id,p.doc_id,1,1.) for p in docs]
    return resolve(query+' CITY-22/1?',hits,{p.page_id:p for p in docs})

class VersionTests(unittest.TestCase):
    def test_hour(self):
        self.assertEqual(read_line("Submission deadline 03/07/2026 at 5 pm IST"),"2026-07-03 17:00 IST")

    def setUp(self):
        self.base=page(1,"Bid deadline: 11/10/2026")
        self.change=page(2,"Revised bid deadline: 2026-10-18","CITY-22/1","2026-10-03")
        self.last=page(3,"Last date extended to 24 October 2026, 5:00 PM","CITY-22/2","2026-10-07")
        self.docs=[self.last,self.base,self.change]

    def test_dates(self):
        for value in ['11/10/2026','11-Oct-2026','11.10.2026','11 October 2026','2026-10-11']:
            self.assertEqual(read_line('Bid deadline: '+value),'2026-10-11')
        self.assertEqual(read_line('Bid deadline: 31/02/2026'),'')
        self.assertEqual(read_line('Bid deadline: 12/10/2026 25:30'),'')
        self.assertIsNone(read_line('Bid opening date: 12/10/2026'))

    def test_public_formats(self):
        # NIPER Mohali CPP72/2025 (eProcure) and BIS November 2025, adapted.
        self.assertEqual(read_line("Bid Submission End Date 30-Jan-2025 03:00 PM Bid Opening Date 31-Jan-2025 03:00 PM"),"2025-01-30 15:00")
        self.assertEqual(read_line("Last date of submission of bids extended to 27 November 2025 (14.30 hrs) and technical bids will be opened at 15.00 hrs"),"2025-11-27 14:30")

    def test_chain(self):
        r=ask("Compare original and revised bid deadlines for",self.docs)
        self.assertEqual(r.status,'CONFLICT')
        self.assertIn('2026-10-24 17:00',r.answer)
        self.assertIn('2026-10-11',r.answer)
        self.assertTrue(all(c.verified_in_context for c in r.citations))
        self.assertEqual(ask('Latest deadline for',self.docs).status,'ANSWERED')

    def test_siblings(self):
        self.last.metadata.supersedes_ref='CITY-22/1'
        self.assertIn('2026-10-24',ask('Latest deadline for',self.docs).answer)
        self.last.metadata.date=''
        self.assertEqual(ask('Latest deadline for',self.docs).status,'ABSTAIN')

    def test_unresolved(self):
        for text in ['Extension pending','Deadline extended until further notice','Revised bid deadline: 32/10/2026']:
            self.last.markdown=text
            self.assertEqual(ask('Latest deadline for',self.docs).status,'ABSTAIN')
            self.assertIn('2026-10-11',ask('Original deadline for',self.docs).answer)
        self.assertEqual(ask('Original deadline and minimum experience for',self.docs).status,'ABSTAIN')
