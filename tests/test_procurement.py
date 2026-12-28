import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sandarbh.schemas import PageArtifact, PageMetadata, RetrievedItem
from sandarbh.procurement import resolve, scope, linked

def doc(name, ref, text, parent="", issuer="Delhi"):
    return PageArtifact(name+"#p001",name,1,"",text,
        metadata=PageMetadata(name,1,ref_no=ref,supersedes_ref=parent,issuing_body=issuer))

class ProcurementTest(unittest.TestCase):
    def setUp(self):
        self.old=doc("alpha","ABC-77/01","Bid deadline: 2026-01-15\n| Power (HP) | Units | Bid security |\n|---|---|---|\n| 5 | 13 | INR 5600 |")
        self.new=doc("beta","XYZ-77/02","Revised bid deadline: 2026-01-21\nRevised EMD for 5 HP: INR 3500","ABC-77/01")
        self.other=doc("other","ABC-77/010","Bid deadline: 2026-02-22")
        self.pages=[self.old,self.new,self.other]

    def ask(self,q):
        return resolve(q,[RetrievedItem(p.page_id,p.doc_id,1,1) for p in self.pages],
                       {p.page_id:p for p in self.pages})

    def test_versions(self):
        self.assertIn("01-15", self.ask("Original bid deadline ABC-77/01").answer)
        self.assertIn("01-21", self.ask("Latest deadline ABC-77/01").answer)
        self.assertEqual(self.ask("Original EMD for 5 HP ABC-77/01").status,"ANSWERED")
        self.assertIn("13",self.ask("Original quantity for 5 HP ABC-77/01").answer)
        r=self.ask("Compare EMD for 5 HP ABC-77/01 and XYZ-77/02")
        self.assertEqual(r.status,"CONFLICT")
        self.assertEqual([c.doc_id for c in r.citations],["alpha","beta"])
        self.assertTrue(all(c.verified_in_context for c in r.citations))
        self.assertEqual((r.conflicts[0].value_a,r.conflicts[0].value_b),("INR 5600","INR 3500"))

    def test_reject_ambiguity(self):
        self.assertFalse(linked(self.other,self.new))
        self.assertEqual(scope("ABC-77/01 and ABC-77/010",self.pages),[])
        self.assertEqual(self.ask("Latest deadline ABC-77/99").status,"ABSTAIN")
        self.new.metadata.issuing_body="Other office"
        self.assertFalse(linked(self.old,self.new))
        self.assertEqual(self.ask("Latest deadline ABC-77/01").status,"ABSTAIN")
        self.pages.append(doc("duplicate","ABC-77/01","Bid deadline: 2026-03-03"))
        self.assertEqual(self.ask("Original deadline ABC-77/01").status,"ABSTAIN")
