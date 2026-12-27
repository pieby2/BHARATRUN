"""Ingest any unseen folder of PDFs/PNGs with Patram 1.5 OCR 3.0 into a JSONL cache.

Example:
    python scripts/ingest_folder.py --corpus_dir data/my_public_pdfs --out outputs/cache/pages_custom.jsonl --backend hf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sandarbh.config import SandarbhConfig  # noqa: E402
from sandarbh.parser import parse_page, save_pages_jsonl  # noqa: E402
from sandarbh.patram_client import PatramClient  # noqa: E402
from sandarbh.pdf_utils import discover_documents  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs/images using Patram 1.5 OCR 3.0.")
    parser.add_argument("--corpus_dir", required=True, help="Folder containing PDFs or PNG/JPG pages.")
    parser.add_argument("--out", default="outputs/cache/pages_custom.jsonl")
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "vllm", "cache", "mock"])
    parser.add_argument("--quantization", default="auto", choices=["auto", "none", "4bit", "8bit"])
    parser.add_argument("--vllm_url", default="http://localhost:8000/v1")
    parser.add_argument("--cache_dir", default="outputs/cache")
    args = parser.parse_args()

    records = discover_documents(args.corpus_dir)
    if not records:
        raise SystemExit(f"No PDFs or images found in {args.corpus_dir}")

    cfg = SandarbhConfig(
        backend=args.backend,  # type: ignore[arg-type]
        quantization=args.quantization,  # type: ignore[arg-type]
        vllm_url=args.vllm_url,
        cache_dir=args.cache_dir,
    )
    client = PatramClient(cfg)
    pages = []
    for doc_id, page_no, img_path, raw_txt in tqdm(records, desc="Patram 1.5 OCR 3.0"):
        pages.append(
            parse_page(
                doc_id=doc_id,
                page_no=page_no,
                image_path=img_path,
                client=client,
                config=cfg,
                raw_text_baseline=raw_txt,
            )
        )
    save_pages_jsonl(pages, args.out)
    print(f"[ingest_folder] Saved {len(pages)} parsed pages to {args.out}")


if __name__ == "__main__":
    main()
