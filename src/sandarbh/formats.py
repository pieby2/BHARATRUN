"""Track 2 core experiment: 4 Patram 1.5 output formats (+ real Tesseract OCR) x 3 chunkers.

Directly answers the Patram Innovision Track 2 brief:
"What is the best way to turn Patram's output (plain text, Markdown, HTML, JSON, captions)
and chunking strategy into a system that finds and answers questions across many documents?"
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Literal

from .config import SandarbhConfig
from .parser import extract_json_object, split_fixed_chunks
from .patram_client import PatramClient
from .pdf_utils import try_tesseract_ocr
from .prompts import (
    OCR3_HTML_PARSE_PROMPT,
    OCR3_JSON_STRUCTURED_PROMPT,
    OCR3_PAGE_PARSE_PROMPT,
    OCR3_PLAIN_TEXT_PROMPT,
)
from .retrieval import HybridRetriever
from .schemas import Chunk, PageArtifact, PageMetadata

FormatName = Literal["tesseract_ocr", "plain_text", "markdown", "html", "json_structured"]
ChunkerName = Literal["page_level", "fixed_window", "element_atomic"]

FORMAT_PROMPTS: dict[str, str] = {
    "plain_text": OCR3_PLAIN_TEXT_PROMPT,
    "markdown": OCR3_PAGE_PARSE_PROMPT,
    "html": OCR3_HTML_PARSE_PROMPT,
    "json_structured": OCR3_JSON_STRUCTURED_PROMPT,
}

_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_HTML_BLOCK_RE = re.compile(
    r"(<table\b.*?</table>|<figure\b.*?</figure>|<aside\b.*?</aside>)",
    re.IGNORECASE | re.DOTALL,
)
_HTML_SPLIT_RE = re.compile(r"(?=<h[1-4]\b)", re.IGNORECASE)
_STRIP_TAGS_RE = re.compile(r"<[^>]+>")


def parse_page_format(
    page_id: str,
    doc_id: str,
    page_no: int,
    image_path: str | Path,
    fmt: FormatName,
    client: PatramClient,
    config: SandarbhConfig,
) -> dict[str, Any]:
    """Parse one page image in a specific format (or via Tesseract OCR baseline)."""
    img_str = str(image_path)
    if fmt == "tesseract_ocr":
        import time

        t0 = time.perf_counter()
        text = try_tesseract_ocr(img_str)
        lat = round(time.perf_counter() - t0, 3)
        return {
            "page_id": page_id,
            "doc_id": doc_id,
            "page_no": page_no,
            "image_path": img_str,
            "format": fmt,
            "content": text,
            "latency_s": lat,
            "available": bool(text.strip()),
        }

    prompt = FORMAT_PROMPTS[fmt]
    text, lat = client.generate(
        prompt,
        image_paths=[img_str],
        max_new_tokens=config.max_new_tokens_parse,
        prompt_tag=f"fmt:{fmt}:{page_id}",
    )
    return {
        "page_id": page_id,
        "doc_id": doc_id,
        "page_no": page_no,
        "image_path": img_str,
        "format": fmt,
        "content": text,
        "latency_s": lat,
        "available": bool(text.strip()),
    }


def _strip_html_keep_pipes(html_text: str) -> str:
    txt = re.sub(r"</(tr|p|div|li|h[1-6]|figcaption)>", "\n", html_text, flags=re.IGNORECASE)
    txt = re.sub(r"</(td|th)>", " | ", txt, flags=re.IGNORECASE)
    txt = _STRIP_TAGS_RE.sub("", txt)
    txt = re.sub(r"[ \t]+", " ", txt)
    return re.sub(r"\n{3,}", "\n\n", txt).strip()


def _flatten_json_to_chunks(raw_json: str, page_id: str, doc_id: str, page_no: int, img_path: str) -> list[Chunk]:
    """Emit atomic chunks per section, table (with caption), figure caption, and key-values."""
    obj = extract_json_object(raw_json)
    if not obj:
        return [
            Chunk(
                chunk_id=f"{page_id}#jraw",
                page_id=page_id,
                doc_id=doc_id,
                page_no=page_no,
                chunk_type="text",
                text=raw_json.strip(),
                image_path=img_path,
            )
        ]

    header_bits = [str(obj.get("title", "")).strip(), str(obj.get("ref_no", "")).strip(), str(obj.get("date", "")).strip()]
    prefix = f"[{doc_id} p={page_no} " + " | ".join(b for b in header_bits if b) + "]\n"
    chunks: list[Chunk] = []
    seq = 0

    for sec in obj.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        body = f"{sec.get('heading', '')}: {sec.get('text', '')}".strip(": ").strip()
        if body:
            seq += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{page_id}#js{seq}",
                    page_id=page_id,
                    doc_id=doc_id,
                    page_no=page_no,
                    chunk_type="text",
                    text=prefix + body,
                    section_header=str(sec.get("heading", "")),
                    image_path=img_path,
                )
            )

    for tbl in obj.get("tables") or []:
        if not isinstance(tbl, dict):
            continue
        cap = str(tbl.get("caption", "")).strip()
        headers = tbl.get("headers") or []
        rows = tbl.get("rows") or []
        lines = ([f"TABLE: {cap}"] if cap else ["TABLE"])
        if headers:
            lines.append(" | ".join(str(h) for h in headers))
        for r in rows:
            if isinstance(r, list):
                lines.append(" | ".join(str(c) for c in r))
        seq += 1
        chunks.append(
            Chunk(
                chunk_id=f"{page_id}#jt{seq}",
                page_id=page_id,
                doc_id=doc_id,
                page_no=page_no,
                chunk_type="table",
                text=prefix + "\n".join(lines),
                section_header=cap,
                image_path=img_path,
            )
        )

    for cap in obj.get("figures_captions") or []:
        cap_s = str(cap).strip()
        if cap_s:
            seq += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{page_id}#jf{seq}",
                    page_id=page_id,
                    doc_id=doc_id,
                    page_no=page_no,
                    chunk_type="text",
                    text=prefix + f"FIGURE: {cap_s}",
                    image_path=img_path,
                )
            )

    kvs = obj.get("key_values") or []
    stamps = obj.get("stamps_and_notes") or []
    kv_lines = [f"{kv.get('label', '')}: {kv.get('value', '')}" for kv in kvs if isinstance(kv, dict)]
    if stamps:
        kv_lines.append("STAMPS/NOTES: " + "; ".join(str(s) for s in stamps if s))
    if kv_lines:
        chunks.append(
            Chunk(
                chunk_id=f"{page_id}#jkv",
                page_id=page_id,
                doc_id=doc_id,
                page_no=page_no,
                chunk_type="metadata",
                text=prefix + "\n".join(kv_lines),
                image_path=img_path,
            )
        )

    return chunks or [
        Chunk(
            chunk_id=f"{page_id}#jfallback",
            page_id=page_id,
            doc_id=doc_id,
            page_no=page_no,
            chunk_type="text",
            text=json.dumps(obj, ensure_ascii=False),
            image_path=img_path,
        )
    ]


def chunk_formatted_page(
    record: dict[str, Any],
    chunker: ChunkerName,
    fixed_size_chars: int = 600,
    fixed_overlap_chars: int = 100,
) -> list[Chunk]:
    """Chunk one formatted page record using page_level, fixed_window, or element_atomic."""
    page_id = record["page_id"]
    doc_id = record["doc_id"]
    page_no = int(record["page_no"])
    img_path = record.get("image_path", "")
    fmt = record["format"]
    content = (record.get("content") or "").strip()
    if not content:
        return []

    if chunker == "page_level":
        text = _strip_html_keep_pipes(content) if fmt == "html" else content
        return [
            Chunk(
                chunk_id=f"{page_id}#page",
                page_id=page_id,
                doc_id=doc_id,
                page_no=page_no,
                chunk_type="text",
                text=text,
                image_path=img_path,
            )
        ]

    if chunker == "fixed_window":
        text = _strip_html_keep_pipes(content) if fmt == "html" else content
        return [
            Chunk(
                chunk_id=f"{page_id}#fw{i}",
                page_id=page_id,
                doc_id=doc_id,
                page_no=page_no,
                chunk_type="fixed",
                text=piece,
                image_path=img_path,
            )
            for i, piece in enumerate(
                split_fixed_chunks(text, size_chars=fixed_size_chars, overlap_chars=fixed_overlap_chars),
                start=1,
            )
        ]

    # element_atomic
    if fmt == "json_structured":
        return _flatten_json_to_chunks(content, page_id, doc_id, page_no, img_path)

    if fmt == "html":
        chunks: list[Chunk] = []
        seq = 0
        parts = _HTML_BLOCK_RE.split(content)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            low = part.lower()
            if low.startswith("<table"):
                seq += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{page_id}#ht{seq}",
                        page_id=page_id,
                        doc_id=doc_id,
                        page_no=page_no,
                        chunk_type="table",
                        text=_strip_html_keep_pipes(part),
                        image_path=img_path,
                    )
                )
            elif low.startswith(("<figure", "<aside")):
                seq += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{page_id}#hf{seq}",
                        page_id=page_id,
                        doc_id=doc_id,
                        page_no=page_no,
                        chunk_type="text",
                        text=_strip_html_keep_pipes(part),
                        image_path=img_path,
                    )
                )
            else:
                for sec in _HTML_SPLIT_RE.split(part):
                    clean = _strip_html_keep_pipes(sec)
                    if not clean:
                        continue
                    for piece in split_fixed_chunks(clean, size_chars=fixed_size_chars, overlap_chars=100):
                        seq += 1
                        chunks.append(
                            Chunk(
                                chunk_id=f"{page_id}#hp{seq}",
                                page_id=page_id,
                                doc_id=doc_id,
                                page_no=page_no,
                                chunk_type="text",
                                text=piece,
                                image_path=img_path,
                            )
                        )
        return chunks

    # markdown & plain_text atomic table/heading splitter
    lines = content.splitlines()
    chunks = []
    text_buf: list[str] = []
    tbl_buf: list[str] = []
    header = doc_id
    seq = 0

    def flush_txt() -> None:
        nonlocal seq
        body = "\n".join(text_buf).strip()
        text_buf.clear()
        if not body:
            return
        for piece in split_fixed_chunks(body, size_chars=fixed_size_chars, overlap_chars=100):
            seq += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{page_id}#t{seq}",
                    page_id=page_id,
                    doc_id=doc_id,
                    page_no=page_no,
                    chunk_type="text",
                    text=f"[{header}]\n{piece}" if fmt == "markdown" else piece,
                    section_header=header,
                    image_path=img_path,
                )
            )

    def flush_tbl() -> None:
        nonlocal seq
        if len(tbl_buf) >= 2:
            seq += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{page_id}#tbl{seq}",
                    page_id=page_id,
                    doc_id=doc_id,
                    page_no=page_no,
                    chunk_type="table",
                    text=f"[TABLE {header}]\n" + "\n".join(tbl_buf),
                    section_header=header,
                    image_path=img_path,
                )
            )
        else:
            text_buf.extend(tbl_buf)
        tbl_buf.clear()

    for ln in lines:
        if fmt == "markdown" and _TABLE_LINE_RE.match(ln):
            flush_txt()
            tbl_buf.append(ln)
        else:
            if tbl_buf:
                flush_tbl()
            if fmt == "markdown" and ln.strip().startswith("#"):
                flush_txt()
                header = ln.strip().lstrip("#").strip() or header
            text_buf.append(ln)
    if tbl_buf:
        flush_tbl()
    flush_txt()
    return chunks


def ndcg_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int = 5) -> float:
    if not gold_ids:
        return 0.0
    dcg = 0.0
    for rank, pid in enumerate(retrieved_ids[:k], start=1):
        if pid in gold_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_matrix(
    records_by_fmt: dict[str, list[dict[str, Any]]],
    queries: list[dict[str, Any]],
    config: SandarbhConfig,
    chunkers: tuple[ChunkerName, ...] = ("page_level", "fixed_window", "element_atomic"),
    retrieval_mode: str = "hybrid",
    enable_reranker: bool = False,
    force_dense_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate every (format, chunker) cell fairly with R@1, R@3, R@5, MRR, NDCG@5."""
    rows: list[dict[str, Any]] = []
    answerable = [q for q in queries if q.get("gold_pages")]

    for fmt, records in records_by_fmt.items():
        if not records:
            continue
        avg_lat = round(sum(float(r.get("latency_s", 0.0)) for r in records) / max(1, len(records)), 2)
        non_empty = sum(1 for r in records if (r.get("content") or "").strip())
        dummy_pages = [
            PageArtifact(
                page_id=r["page_id"],
                doc_id=r["doc_id"],
                page_no=int(r["page_no"]),
                image_path=r.get("image_path", ""),
                markdown=r.get("content", ""),
                metadata=PageMetadata(doc_id=r["doc_id"], page_no=int(r["page_no"])),
            )
            for r in records
        ]

        for chunker in chunkers:
            chunks: list[Chunk] = []
            for r in records:
                chunks.extend(chunk_formatted_page(r, chunker))

            if not chunks:
                rows.append(
                    {
                        "format": fmt,
                        "chunker": chunker,
                        "mode": retrieval_mode,
                        "non_empty_pages": non_empty,
                        "n_chunks": 0,
                        "avg_chunk_chars": 0,
                        "avg_parse_s": avg_lat,
                        "r1": 0.0,
                        "r3": 0.0,
                        "r5": 0.0,
                        "mrr": 0.0,
                        "ndcg5": 0.0,
                    }
                )
                continue

            cfg_copy = SandarbhConfig(**{**config.__dict__, "enable_reranker": enable_reranker})
            retr = HybridRetriever(
                chunks,
                dummy_pages,
                cfg_copy,
                mode=retrieval_mode,
                force_dense_fallback=force_dense_fallback,
            )

            r1 = r3 = r5 = mrr = ndcg = 0.0
            for q in answerable:
                gold = set(q["gold_pages"])
                hits = retr.retrieve(q["query"], top_k_pages=5, enable_amendment_expansion=False)
                ids = [h.page_id for h in hits]
                r1 += len(gold & set(ids[:1])) / len(gold)
                r3 += len(gold & set(ids[:3])) / len(gold)
                r5 += len(gold & set(ids[:5])) / len(gold)
                ndcg += ndcg_at_k(ids, gold, k=5)
                for rank, pid in enumerate(ids, start=1):
                    if pid in gold:
                        mrr += 1.0 / rank
                        break

            n = max(1, len(answerable))
            rows.append(
                {
                    "format": fmt,
                    "chunker": chunker,
                    "mode": retrieval_mode + ("+rerank" if enable_reranker else ""),
                    "non_empty_pages": non_empty,
                    "n_chunks": len(chunks),
                    "avg_chunk_chars": round(sum(len(c.text) for c in chunks) / len(chunks), 0),
                    "avg_parse_s": avg_lat,
                    "r1": round(r1 / n, 4),
                    "r3": round(r3 / n, 4),
                    "r5": round(r5 / n, 4),
                    "mrr": round(mrr / n, 4),
                    "ndcg5": round(ndcg / n, 4),
                }
            )
    return rows


def format_matrix_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Output Format | Chunker | Retriever | Chunks | Avg Chars | Parse s/pg | R@1 | R@3 | R@5 | MRR | NDCG@5 |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['format']}` | `{r['chunker']}` | `{r['mode']}` | {r['n_chunks']} | "
            f"{int(r['avg_chunk_chars'])} | {r['avg_parse_s']:.1f} | "
            f"{r['r1']:.3f} | {r['r3']:.3f} | {r['r5']:.3f} | {r['mrr']:.3f} | {r['ndcg5']:.3f} |"
        )
    return "\n".join(lines)
