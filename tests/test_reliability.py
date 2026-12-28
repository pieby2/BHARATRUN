import unittest
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sandarbh.config import SandarbhConfig
from sandarbh.parser import load_pages_jsonl
from sandarbh.replay import Recording
from sandarbh.patram_client import _hash_key
from sandarbh.qa import _verify_citations
from sandarbh.schemas import PageArtifact, RetrievedItem
from sandarbh.baselines import build_variant


class Reliability(unittest.TestCase):
    def test_quote(self):
        page = PageArtifact("x", "d", 1, "", "The official amount is 500 rupees.")
        hits = [RetrievedItem("x", "d", 1, 1)]
        for quote in ("", "official amount is 999", "50", "00 rupees"):
            self.assertFalse(_verify_citations([dict(doc_id="d", page_no=1, quote=quote)], hits,
                                               {"x": page})[0].verified_in_context)

    def test_cache(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "page.png"
            p.write_bytes(b"first")
            key = _hash_key("q", [p])
            p.write_bytes(b"second")
            self.assertNotEqual(key, _hash_key("q", [p]))

    def test_empty_hits(self):
        pages = load_pages_jsonl(ROOT / "outputs/cache/pages_synthetic.jsonl")
        for mode in ("ablation_bm25_only", "b3_sandarbh"):
            self.assertFalse(build_variant(mode, pages, SandarbhConfig(), True).retriever.retrieve("zzzzqqqqq"))

    def test_recorded_queries(self):
        import json
        pages = load_pages_jsonl(ROOT / "outputs/cache/pages_synthetic.jsonl")
        recording = Recording(ROOT / "outputs/cache")
        queries = json.loads((ROOT / "data/synthetic_corpus/ground_truth.json").read_text("utf8"))["queries"]
        for q in queries:
            answer = recording.answer("b3_sandarbh", q["query"], {p.page_id:p for p in pages}, SandarbhConfig())
            if q["expected_status"] == "ANSWERED":
                self.assertFalse(answer.conflicts)
            if not answer.json_valid:
                self.assertEqual(answer.status, "ABSTAIN")
        with self.assertRaises(LookupError):
            recording.answer("b3_sandarbh", queries[0]["query"] + " changed", {p.page_id:p for p in pages}, SandarbhConfig())
