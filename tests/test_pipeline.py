"""End-to-end zero-GPU unit & smoke tests for Sandarbh (Track 2).

Run:
    python -m unittest tests/test_pipeline.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_synthetic_corpus import generate_corpus  # noqa: E402
from sandarbh.baselines import build_variant, run_query  # noqa: E402
from sandarbh.config import SandarbhConfig  # noqa: E402
from sandarbh.conflict import detect_conflicts  # noqa: E402
from sandarbh.formats import chunk_formatted_page, evaluate_matrix, ndcg_at_k  # noqa: E402
from sandarbh.parser import build_atomic_chunks, extract_json_object, extract_markdown_tables  # noqa: E402
from sandarbh.patram_client import PatramClient  # noqa: E402
from sandarbh.retrieval import HybridRetriever, tokenize_indic_safe  # noqa: E402
from sandarbh.schemas import PageArtifact, PageMetadata, RetrievedItem  # noqa: E402


class TestSandarbhPipeline(unittest.TestCase):
    def test_indic_safe_tokenizer_keeps_matras_and_ref_ids(self) -> None:
        tokens = tokenize_indic_safe("Circular SYN-DL-2026/11: योजना सारांश पूंजीगत सहायता 40%")
        self.assertIn("syn-dl-2026/11", tokens)
        self.assertIn("2026", tokens)
        self.assertIn("योजना", tokens)
        self.assertIn("सारांश", tokens)
        self.assertIn("पूंजीगत", tokens)

    def test_extract_markdown_tables_atomic(self) -> None:
        md = (
            "# Fee Schedule\n"
            "Intro line.\n\n"
            "| Category | Cap | Fee |\n"
            "| :--- | :---: | :---: |\n"
            "| Nano | Rs 50,000 | 2.5% |\n"
            "| MSME | Rs 5,00,000 | 1.5% |\n\n"
            "Closing paragraph."
        )
        tables = extract_markdown_tables(md)
        self.assertEqual(len(tables), 1)
        self.assertIn("MSME", tables[0])

        page = PageArtifact(
            page_id="DOC#p001",
            doc_id="DOC",
            page_no=1,
            image_path="x.png",
            markdown=md,
            metadata=PageMetadata(doc_id="DOC", page_no=1, ref_no="SYN-1", date="2026-08-10"),
        )
        cfg = SandarbhConfig(chunk_size_chars=120, use_atomic_tables=True)
        chunks = build_atomic_chunks(page, cfg)
        tbl_chunks = [c for c in chunks if c.chunk_type == "table"]
        self.assertEqual(len(tbl_chunks), 1)
        self.assertIn("Nano", tbl_chunks[0].text)
        self.assertIn("MSME", tbl_chunks[0].text)

    def test_extract_json_object_handles_fences(self) -> None:
        raw = "Here is the result:\n```json\n{\"status\": \"CONFLICT\", \"answer\": \"3 vs 5\", \"citations\": []}\n```"
        obj = extract_json_object(raw)
        self.assertEqual(obj["status"], "CONFLICT")
        self.assertEqual(obj["answer"], "3 vs 5")

    def test_amendment_expansion_and_conflict_detection(self) -> None:
        p1 = PageArtifact(
            page_id="MASTER#p001",
            doc_id="MASTER",
            page_no=1,
            image_path="",
            markdown="Master Direction SYN-DL-2025/04 cooling-off period 3 calendar days.",
            metadata=PageMetadata(
                doc_id="MASTER",
                page_no=1,
                ref_no="SYN-DL-2025/04",
                date="2025-04-15",
                key_numbers=[{"label": "cooling-off period", "value": "3 calendar days"}],
            ),
        )
        p2 = PageArtifact(
            page_id="AMEND#p001",
            doc_id="AMEND",
            page_no=1,
            image_path="",
            markdown="Circular SYN-DL-2026/11 supersedes SYN-DL-2025/04 cooling-off period 5 business days.",
            metadata=PageMetadata(
                doc_id="AMEND",
                page_no=1,
                ref_no="SYN-DL-2026/11",
                supersedes_ref="SYN-DL-2025/04",
                date="2026-08-10",
                key_numbers=[{"label": "cooling-off period", "value": "5 business days"}],
            ),
        )
        cfg = SandarbhConfig(top_k_pages=1, enable_amendment_expansion=True)
        chunks = build_atomic_chunks(p1, cfg) + build_atomic_chunks(p2, cfg)
        retr = HybridRetriever(chunks, [p1, p2], cfg, mode="hybrid", force_dense_fallback=True)
        hits = retr.retrieve("SYN-DL-2025/04 cooling-off period")
        hit_ids = {h.page_id for h in hits}
        # Amendment expansion should pull BOTH docs!
        self.assertEqual(hit_ids, {"MASTER#p001", "AMEND#p001"})

        page_map = {p1.page_id: p1, p2.page_id: p2}
        conflicts = detect_conflicts(hits, page_map, query="cooling-off period")
        self.assertEqual(len(conflicts), 1)
        self.assertIn("supersedes", conflicts[0].resolution_hint)

    def test_qa_conflict_upgrade_and_abstention(self) -> None:
        p1 = PageArtifact(
            page_id="MASTER#p001",
            doc_id="MASTER",
            page_no=1,
            image_path="",
            markdown="Cooling-off period is 3 calendar days.",
            metadata=PageMetadata(
                doc_id="MASTER",
                page_no=1,
                ref_no="SYN-DL-2025/04",
                date="2025-04-15",
                key_numbers=[{"label": "cooling-off period", "value": "3 calendar days"}],
            ),
        )
        p2 = PageArtifact(
            page_id="AMEND#p001",
            doc_id="AMEND",
            page_no=1,
            image_path="",
            markdown="Supersedes SYN-DL-2025/04: cooling-off period is 5 business days.",
            metadata=PageMetadata(
                doc_id="AMEND",
                page_no=1,
                ref_no="SYN-DL-2026/11",
                supersedes_ref="SYN-DL-2025/04",
                date="2026-08-10",
                key_numbers=[{"label": "cooling-off period", "value": "5 business days"}],
            ),
        )
        cfg = SandarbhConfig(backend="mock", enable_multi_image_qa=False)
        # Simulate model answering stale value while missing conflict; deterministic guard catches it!
        mock_reply = json.dumps(
            {
                "status": "ANSWERED",
                "answer": "Cooling-off period is 3 calendar days.",
                "citations": [{"doc_id": "MASTER", "page_no": 1, "quote": "3 calendar days"}],
            }
        )
        client = PatramClient(cfg, mock_responses={"qa:b3_sandarbh:What is the cooling-off period?": mock_reply})
        variant = build_variant("b3_sandarbh", [p1, p2], cfg, force_dense_fallback=True)
        res = run_query(variant, "What is the cooling-off period?", {p1.page_id: p1, p2.page_id: p2}, client, cfg)
        self.assertEqual(res.status, "CONFLICT")
        self.assertTrue(res.citations[0].verified_in_context)
        self.assertNotIn("CONFLICT ALERT", res.answer)
        self.assertIn("cooling-off period", res.conflict_summary)

        # Unconfigured mock reply defaults cleanly to ABSTAIN
        client_abs = PatramClient(cfg, mock_responses={})
        res_abs = run_query(variant, "gold loan LTV?", {p1.page_id: p1, p2.page_id: p2}, client_abs, cfg)
        self.assertEqual(res_abs.status, "ABSTAIN")

    def test_synthetic_corpus_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = generate_corpus(tmp)
            self.assertTrue(gt_path.exists())
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            self.assertEqual(len(gt["pages"]), 10)
            self.assertEqual(len(gt["queries"]), 20)
            for p in gt["pages"]:
                self.assertTrue(Path(p["image_path"]).exists())

    def test_format_chunk_matrix_html_and_json_atomic(self) -> None:
        html_rec = {
            "page_id": "H#p001",
            "doc_id": "H",
            "page_no": 1,
            "image_path": "",
            "format": "html",
            "latency_s": 1.0,
            "content": (
                "<h1>Fee Schedule</h1><p>Intro text.</p>"
                "<table><tr><th>Loan</th><th>Cap</th></tr><tr><td>MSME</td><td>Rs 5L</td></tr></table>"
                "<figure><figcaption>APR bar chart showing 12% cap</figcaption></figure>"
            ),
        }
        html_chunks = chunk_formatted_page(html_rec, "element_atomic")
        self.assertTrue(any(c.chunk_type == "table" and "MSME" in c.text and "Rs 5L" in c.text for c in html_chunks))
        self.assertTrue(any("bar chart" in c.text for c in html_chunks))

        json_rec = {
            "page_id": "J#p001",
            "doc_id": "J",
            "page_no": 1,
            "image_path": "",
            "format": "json_structured",
            "latency_s": 1.2,
            "content": json.dumps({
                "title": "Circular 2026",
                "ref_no": "SYN-2026/11",
                "sections": [{"heading": "Scope", "text": "Applies to RDLs."}],
                "tables": [{"caption": "EMD table", "headers": ["Rating", "EMD"], "rows": [["5 HP", "Rs 38,000"]]}],
                "figures_captions": ["Trend line peaking at 95% uptime"],
                "key_values": [{"label": "EMD", "value": "Rs 38,000"}],
            }),
        }
        json_chunks = chunk_formatted_page(json_rec, "element_atomic")
        self.assertGreaterEqual(len(json_chunks), 4)
        self.assertTrue(any(c.chunk_type == "table" and "38,000" in c.text for c in json_chunks))
        self.assertAlmostEqual(ndcg_at_k(["A", "B", "C"], {"B"}, k=5), 1.0 / (1.584962500721156), places=4)

        rows = evaluate_matrix(
            {"html": [html_rec], "json_structured": [json_rec]},
            [{"query": "MSME Rs 5L fee", "gold_pages": ["H#p001"]}],
            SandarbhConfig(),
            chunkers=("page_level", "element_atomic"),
            retrieval_mode="bm25",
            force_dense_fallback=True,
        )
        self.assertEqual(len(rows), 4)


if __name__ == "__main__":
    unittest.main()
