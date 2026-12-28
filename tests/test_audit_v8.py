import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_v8 import experiment,fuse

class AuditTests(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(fuse(['z','b'],['a','b']),['b','a','z'])
        self.assertEqual(fuse(['a','a'],[]),['a'])
    def test_results(self):
        d=experiment()
        self.assertEqual(len(d['errors']),33)
        self.assertEqual(len(d['checks']),12)
        self.assertTrue(all(c['Pass'] for c in d['checks']))
        self.assertEqual([r['R@1'] for r in d['scores']],[57,69,66])


class RecordedTenderDemoTests(unittest.TestCase):
    def test_dated_reference_and_deadline_table(self):
        from sandarbh.parser import load_pages_jsonl
        from sandarbh.procurement import scope,impact,linked
        from dataclasses import replace
        root=Path(__file__).resolve().parents[1]
        pages=load_pages_jsonl(root/'outputs/cache/pages_synthetic.jsonl')
        family=scope('RFP-GP-2026/88',pages)
        self.assertEqual(len(family),3)
        old=next(p for p in family if p.metadata.date=='2026-06-01')
        new=next(p for p in family if p.metadata.supersedes_ref)
        self.assertTrue(linked(old,new))
        wrong=replace(new,metadata=replace(new.metadata,supersedes_ref='RFP-GP-2026/88 dated 2026-06-02'))
        self.assertFalse(linked(old,wrong))
        changes={r['Condition']:r for r in impact(family)}
        self.assertEqual((changes['bid deadline']['Original'],changes['bid deadline']['Revised'],changes['bid deadline']['Status']),
                         ('2026-07-05 17:00 IST','2026-07-20 17:00 IST','Changed'))
        self.assertEqual(changes['EMD for 5 HP']['Revised'],'Rs 38,000')
