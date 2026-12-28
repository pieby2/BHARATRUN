"""Session-local ingestion, dated evidence selection and PDF evidence locations."""
import re
from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw
from .parser import parse_page
from .pdf_utils import discover_documents


def ingest(files, root, client, config):
    if client.backend not in ("hf", "vllm"):
        raise ValueError("Select HF or vLLM to parse new documents.")
    if not files or len(files) > 12 or sum(f.size for f in files) > 40 * 1024**2:
        raise ValueError("Choose 1–12 files, up to 40 MB combined.")
    root = Path(root)
    sources = {}
    total = 0
    for i, upload in enumerate(files):
        suffix = Path(upload.name).suffix.lower()
        if suffix not in (".png", ".jpg", ".jpeg", ".pdf", ".webp"):
            raise ValueError("Unsupported document format.")
        name = re.sub(r"[^\w-]", "_", Path(upload.name).stem)[:60] + "_file"
        path = root / f"doc{i+1}_{name}{suffix}"
        path.write_bytes(upload.getvalue())
        if suffix == ".pdf":
            import pypdfium2 as pdfium
            with pdfium.PdfDocument(str(path)) as pdf:
                total += len(pdf)
                for page in pdf:
                    w, h = page.get_size()
                    if w*h*(175/72)**2 > 25_000_000:
                        raise ValueError("PDF page too large to render.")
                    page.close()
            sources[path.stem] = path
        else:
            with Image.open(path) as img:
                if img.width * img.height > 25_000_000:
                    raise ValueError("Image too large.")
                img.verify()
            total += 1
        if total > 24:
            raise ValueError("Use no more than 24 pages per packet.")
    pages = [parse_page(doc, n, image, client, config, raw_text_baseline=text)
             for doc, n, image, text in discover_documents(root)]
    if not pages:
        raise ValueError("No pages found.")
    return pages, sources


def dated_pages(pages, cutoff):
    if cutoff is None:
        return pages
    selected = []
    for page in pages:
        try:
            if date.fromisoformat(page.metadata.date) <= cutoff:
                selected.append(page)
        except ValueError:
            continue
    return selected


def links(pages):
    refs = {p.metadata.ref_no.casefold(): p.doc_id for p in pages if p.metadata.ref_no}
    return sorted({(refs.get(p.metadata.supersedes_ref.casefold(), p.metadata.supersedes_ref),
                    p.doc_id, p.metadata.date) for p in pages if p.metadata.supersedes_ref})


def highlighted_pdf(path, n, quote):
    """Only mark a unique, literal PDF text-layer match. Never infer scan coordinates."""
    import pypdfium2 as pdfium
    with pdfium.PdfDocument(str(path)) as pdf:
        page = pdf[n-1]
        if page.get_rotation():
            return None
        text = page.get_textpage()
        search = text.search(quote)
        hit = search.get_next()
        if not hit or search.get_next():
            return None
        count = text.count_rects(*hit)
        rects = [text.get_rect(i) for i in range(count)]
        if not rects:
            return None
        bitmap = page.render(scale=1.5)
        image = bitmap.to_pil().convert("RGB")
        draw = ImageDraw.Draw(image, "RGBA")
        x0, _, _, top = page.get_bbox()
        for l, b, r, t in rects:
            draw.rectangle(((l-x0)*1.5, (top-t)*1.5, (r-x0)*1.5, (top-b)*1.5),
                           fill=(255,201,0,90), outline=(180,105,0,210), width=2)
        return image

