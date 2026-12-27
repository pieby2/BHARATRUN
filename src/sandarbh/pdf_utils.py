"""PDF rendering, safe image sizing, baseline text extraction, and scan degradation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


def ensure_max_size(image: Image.Image, max_px: int = 1280) -> Image.Image:
    """Downscale image proportionally so the longest side is <= max_px."""
    img = image.convert("RGB")
    w, h = img.size
    longest = max(w, h)
    if longest <= max_px:
        return img
    scale = max_px / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def render_pdf_to_images(
    pdf_path: str | Path,
    out_dir: str | Path,
    dpi: int = 175,
    max_px: int = 1280,
) -> list[Path]:
    """Render every page of a PDF into PNG images using pypdfium2."""
    import pypdfium2 as pdfium  # type: ignore

    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = dpi / 72.0

    doc = pdfium.PdfDocument(str(pdf_path))
    rendered: list[Path] = []
    try:
        for i in range(len(doc)):
            page = doc[i]
            bitmap = page.render(scale=scale)
            pil_img = ensure_max_size(bitmap.to_pil(), max_px=max_px)
            out_path = out_dir / f"{pdf_path.stem}_p{i + 1:03d}.png"
            pil_img.save(out_path, format="PNG")
            rendered.append(out_path)
            page.close()
    finally:
        doc.close()
    return rendered


def extract_pdf_text_baseline(pdf_path: str | Path) -> list[str]:
    """Naive digital-text baseline via pypdf (returns empty strings for scanned PDFs)."""
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        return [(page.extract_text() or "").strip() for page in reader.pages]
    except Exception:
        return []


def try_tesseract_ocr(image_path: str | Path) -> str:
    """Optional Tesseract baseline when pytesseract + binary are installed."""
    try:
        import pytesseract  # type: ignore

        img = Image.open(image_path).convert("RGB")
        return (pytesseract.image_to_string(img) or "").strip()
    except Exception:
        return ""


def discover_documents(corpus_dir: str | Path) -> list[tuple[str, int, Path, str]]:
    """Discover PDFs and standalone PNG/JPG page images in corpus_dir.

    Returns list of (doc_id, page_no, image_path, raw_text_baseline).
    """
    corpus_path = Path(corpus_dir)
    img_out = corpus_path / "_rendered_pages"
    records: list[tuple[str, int, Path, str]] = []

    pdfs = sorted(p for p in corpus_path.glob("*.pdf"))
    for pdf in pdfs:
        texts = extract_pdf_text_baseline(pdf)
        rendered = render_pdf_to_images(pdf, img_out)
        for idx, p_img in enumerate(rendered):
            raw_txt = texts[idx] if idx < len(texts) else ""
            records.append((pdf.stem, idx + 1, p_img, raw_txt))

    # Standalone image pages (grouped by doc prefix before _pNNN if present).
    image_files = sorted(
        p
        for p in corpus_path.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    doc_counters: dict[str, int] = {}
    for img_path in image_files:
        stem = img_path.stem
        if "_p" in stem and stem.rsplit("_p", 1)[1].isdigit():
            doc_id, p_str = stem.rsplit("_p", 1)
            page_no = int(p_str)
        else:
            doc_id = stem
            doc_counters[doc_id] = doc_counters.get(doc_id, 0) + 1
            page_no = doc_counters[doc_id]
        records.append((doc_id, page_no, img_path, ""))

    records.sort(key=lambda r: (r[0], r[1]))
    return records


def apply_scan_degradation(
    image: Image.Image,
    rotation_deg: float = -1.8,
    blur_radius: float = 0.9,
    brightness: float = 0.92,
    contrast: float = 0.85,
    stamp_text: str | None = None,
) -> Image.Image:
    """Apply deterministic phone-scan / photocopy artifacts for robustness tests."""
    img = image.convert("RGB")
    if stamp_text:
        overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)
        w, h = img.size
        box = (int(w * 0.56), int(h * 0.08), int(w * 0.92), int(h * 0.19))
        draw.rectangle(box, outline=(185, 32, 32, 130), width=4)
        font = None
        for cand in [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]:
            if Path(cand).exists():
                try:
                    font = ImageFont.truetype(cand, size=30)
                    break
                except Exception:
                    pass
        if font is None:
            font = ImageFont.load_default()
        tw = draw.textbbox((0, 0), stamp_text, font=font)
        tx = box[0] + max(10, ((box[2] - box[0]) - (tw[2] - tw[0])) // 2)
        ty = box[1] + max(10, ((box[3] - box[1]) - (tw[3] - tw[1])) // 2)
        draw.text((tx, ty), stamp_text, fill=(185, 32, 32, 155), font=font)
        rotated_stamp = overlay.rotate(12, resample=Image.Resampling.BICUBIC, center=(w * 0.74, h * 0.14))
        img = Image.alpha_composite(img.convert("RGBA"), rotated_stamp).convert("RGB")

    if abs(rotation_deg) > 0.01:
        img = img.rotate(
            rotation_deg,
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=(244, 241, 234),
        )
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    if not math.isclose(brightness, 1.0):
        img = ImageEnhance.Brightness(img).enhance(brightness)
    if not math.isclose(contrast, 1.0):
        img = ImageEnhance.Contrast(img).enhance(contrast)
    return img


def load_images(paths: Iterable[str | Path], max_px: int = 1280) -> list[Image.Image]:
    """Load and safely resize multiple page images."""
    return [ensure_max_size(Image.open(p), max_px=max_px) for p in paths]
