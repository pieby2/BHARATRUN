import unittest
from pathlib import Path
import sys
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sandarbh.baselines import build_variant, run_query
from sandarbh.config import SandarbhConfig
from sandarbh.parser import load_pages_jsonl
from sandarbh.evidence import lookup, relationships
from sandarbh.retrieval import route_v2


class VerifiedTests(unittest.TestCase):
    def setUp(self):
        self.pages = load_pages_jsonl(Path(__file__).resolve().parents[1]/'outputs/cache/pages_synthetic.jsonl')
        self.cfg = SandarbhConfig(backend="cache")
        self.query = "What is the unit ceiling cost and quantity for 3 HP DC Surface pumps in tender RFP-GP-2026/88?"

    def ask(self, query, client):
        v = build_variant("b6_verified", self.pages, self.cfg, True)
        return run_query(v, query, {p.page_id:p for p in self.pages}, client, self.cfg)

    def test_row(self):
        client = Mock(recording=None)
        result = self.ask(self.query, client)
        client.generate.assert_not_called()
        self.assertEqual(result.evidence_method, "table")
        self.assertIn("1,65,000", result.answer)
        self.assertIn("40", result.answer)
        self.assertTrue(result.citations[0].verified_in_context)
        self.assertIn("| 40 |", result.citations[0].quote)

    def test_ambiguity(self):
        self.assertIsNone(lookup(self.query,self.pages*2))
        self.assertIsNone(lookup(self.query.replace("3 HP","13 HP"),self.pages))
        self.assertIsNone(lookup(self.query.replace("/88","/89"),self.pages))
        self.assertTrue(relationships(self.pages))
        self.assertEqual(route_v2("revised fee for ABC-DF-23"),"hybrid")

    def test_retry_bound(self):
        client = Mock(recording=None)
        client.generate.return_value = ("broken",1)
        result = self.ask("What is the fee cap?",client)
        self.assertEqual(client.generate.call_count,2)
        self.assertEqual(result.status,"ABSTAIN")
