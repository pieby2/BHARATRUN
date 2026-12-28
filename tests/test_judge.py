import sys
import io
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from sandarbh.judge import ingest, dated_pages, links
from sandarbh.config import SandarbhConfig
from sandarbh.schemas import PageArtifact, PageMetadata
from sandarbh.retrieval import route_query


class JudgeTests(unittest.TestCase):
    def test_routes(self):
        self.assertEqual(route_query("SYN-DL-2026/11"), "bm25")
        self.assertEqual(route_query("7.5 HP EMD"), "bm25")
        self.assertEqual(route_query("who must respond to complaints?"), "hybrid")

    def test_dates(self):
        a, b, c = [PageArtifact(n, n, 1, "", "", metadata=PageMetadata(n, 1, date=d))
                   for n,d in zip("abc", ("2025-01-01","2026-05-04","unknown"))]
        a.metadata.ref_no = "ref"
        b.metadata.supersedes_ref = "REF"
        self.assertEqual(dated_pages([a,b,c], date(2025,1,1)), [a])
        self.assertEqual(links([a,b]), [("a","b","2026-05-04")])

    def test_image_packet(self):
        data = io.BytesIO()
        Image.new("RGB",(40,40)).save(data,format="PNG")
        upload = SimpleNamespace(name="../scan_p001.png",size=len(data.getvalue()),getvalue=data.getvalue)
        client = SimpleNamespace(backend="hf",generate=lambda *a,**kw: ('{"title":"Test"}',0))
        with TemporaryDirectory() as root:
            pages, _ = ingest([upload,upload], root, client, SandarbhConfig())
            self.assertEqual(len({p.page_id for p in pages}),2)
            self.assertTrue(all(Path(p.image_path).parent == Path(root) for p in pages))

    def test_pdf_location(self):
        try:
            import pypdfium2
            from pypdf import PdfWriter
        except ImportError:
            self.skipTest("Install PDF requirements for PDF tests")
        from pypdf.generic import DictionaryObject, DecodedStreamObject, NameObject
        from sandarbh.judge import highlighted_pdf
        writer = PdfWriter()
        page = writer.add_blank_page(width=400,height=400)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"):
            DictionaryObject({NameObject("/F1"):font})})
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 15 Tf 40 300 Td (Fee 500 Fee) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        with TemporaryDirectory() as root:
            path = Path(root)/"source.pdf"
            writer.write(str(path))
            self.assertIsNotNone(highlighted_pdf(path,1,"500"))
            self.assertIsNone(highlighted_pdf(path,1,"Fee"))
            self.assertIsNone(highlighted_pdf(path,1,"999"))

