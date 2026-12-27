"""Page ingestion via Patram 1.5 OCR 3.0, atomic table chunking, and JSONL caching."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import SandarbhConfig
from .patram_client import PatramClient
from .prompts import OCR3_METADATA_JSON_PROMPT, OCR3_PAGE_PARSE_PROMPT
from .schemas import Chunk, PageArtifact, PageMetadata

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_ABSTAIN_MARKERS = (
    "i don't know",
    "cannot read",
    "unreadable",
    "insufficient evidence",
    "[unreadable]",
)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extract the first JSON object from model output."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    match = _JSON_BLOCK_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def extract_markdown_tables(markdown: str) -> list[str]:
    """Extract contiguous GitHub-Flavored Markdown table blocks without splitting rows."""
    lines = markdown.splitlines()
    tables: list[str] = []
    current: list[str] = []
    for line in lines:
        if _TABLE_LINE_RE.match(line):
            current.append(line)
        else:
            if len(current) >= 2 and any("---" in ln for ln in current[:3]):
                tables.append("\n".join(current).strip())
            current = []
    if len(current) >= 2 and any("---" in ln for ln in current[:3]):
        tables.append("\n".join(current).strip())
    return tables


def split_fixed_chunks(text: str, size_chars: int = 900, overlap_chars: int = 150) -> list[str]:
    """Naive fixed-window chunker used for fair B0/B1 baselines."""
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= size_chars:
        return [clean]
    step = max(1, size_chars - overlap_chars)
    chunks: list[str] = []
    for start in range(0, len(clean), step):
        piece = clean[start : start + size_chars].strip()
        if piece:
            chunks.append(piece)
        if start + size_chars >= len(clean):
            break
    return chunks


def build_atomic_chunks(page: PageArtifact, config: SandarbhConfig) -> list[Chunk]:
    """Create structure-aware chunks keeping Markdown tables intact as single units."""
    chunks: list[Chunk] = []
    meta = page.metadata
    lines = page.markdown.splitlines()
    current_header = meta.title or page.doc_id
    text_buf: list[str] = []
    table_buf: list[str] = []
    seq = 0

    def flush_text() -> None:
        nonlocal seq
        body = "\n".join(text_buf).strip()
        text_buf.clear()
        if not body:
            return
        for piece in split_fixed_chunks(body, size_chars=config.chunk_size_chars, overlap_chars=120):
            seq += 1
            prefix = f"[doc={page.doc_id} p={page.page_no} section={current_header}"
            if meta.ref_no:
                prefix += f" ref={meta.ref_no}"
            if meta.date:
                prefix += f" date={meta.date}"
            prefix += "]\n"
            chunks.append(
                Chunk(
                    chunk_id=f"{page.page_id}#t{seq}",
                    page_id=page.page_id,
                    doc_id=page.doc_id,
                    page_no=page.page_no,
                    chunk_type="text",
                    text=prefix + piece,
                    section_header=current_header,
                    date=meta.date,
                    ref_no=meta.ref_no,
                    supersedes_ref=meta.supersedes_ref,
                    image_path=page.image_path,
                )
            )

    def flush_table() -> None:
        nonlocal seq
        if len(table_buf) >= 2 and any("---" in ln for ln in table_buf[:3]):
            seq += 1
            tbl = "\n".join(table_buf).strip()
            prefix = f"[TABLE doc={page.doc_id} p={page.page_no} section={current_header}"
            if meta.ref_no:
                prefix += f" ref={meta.ref_no}"
            if meta.date:
                prefix += f" date={meta.date}"
            prefix += "]\n"
            chunks.append(
                Chunk(
                    chunk_id=f"{page.page_id}#tbl{seq}",
                    page_id=page.page_id,
                    doc_id=page.doc_id,
                    page_no=page.page_no,
                    chunk_type="table",
                    text=prefix + tbl,
                    section_header=current_header,
                    date=meta.date,
                    ref_no=meta.ref_no,
                    supersedes_ref=meta.supersedes_ref,
                    image_path=page.image_path,
                )
            )
        else:
            text_buf.extend(table_buf)
        table_buf.clear()

    if config.use_atomic_tables:
        for line in lines:
            if _TABLE_LINE_RE.match(line):
                flush_text()
                table_buf.append(line)
            else:
                if table_buf:
                    flush_table()
                if line.strip().startswith("#"):
                    flush_text()
                    current_header = line.strip().lstrip("#").strip() or current_header
                text_buf.append(line)
        if table_buf:
            flush_table()
        flush_text()
    else:
        for piece in split_fixed_chunks(
            page.markdown,
            size_chars=config.chunk_size_chars,
            overlap_chars=config.chunk_overlap_chars,
        ):
            seq += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{page.page_id}#f{seq}",
                    page_id=page.page_id,
                    doc_id=page.doc_id,
                    page_no=page.page_no,
                    chunk_type="fixed",
                    text=piece,
                    section_header=meta.title,
                    date=meta.date,
                    ref_no=meta.ref_no,
                    supersedes_ref=meta.supersedes_ref,
                    image_path=page.image_path,
                )
            )

    # Compact metadata chunk improves exact ref_no / date / entity routing.
    meta_parts = [
        f"Document: {page.doc_id} (Page {page.page_no})",
        f"Type: {meta.doc_type}" if meta.doc_type else "",
        f"Title: {meta.title}" if meta.title else "",
        f"Ref: {meta.ref_no}" if meta.ref_no else "",
        f"Supersedes: {meta.supersedes_ref}" if meta.supersedes_ref else "",
        f"Date: {meta.date}" if meta.date else "",
        f"Issuer: {meta.issuing_body}" if meta.issuing_body else "",
        f"Entities: {', '.join(meta.entities)}" if meta.entities else "",
    ]
    key_num_txt = "; ".join(
        f"{item.get('label', '')}: {item.get('value', '')}"
        for item in meta.key_numbers
        if isinstance(item, dict) and (item.get("label") or item.get("value"))
    )
    if key_num_txt:
        meta_parts.append(f"Key Metrics: {key_num_txt}")
    meta_text = "\n".join(p for p in meta_parts if p).strip()
    if meta_text and config.use_atomic_tables:
        chunks.append(
            Chunk(
                chunk_id=f"{page.page_id}#meta",
                page_id=page.page_id,
                doc_id=page.doc_id,
                page_no=page.page_no,
                chunk_type="metadata",
                text=meta_text,
                section_header="metadata",
                date=meta.date,
                ref_no=meta.ref_no,
                supersedes_ref=meta.supersedes_ref,
                image_path=page.image_path,
            )
        )

    return chunks


def parse_page(
    doc_id: str,
    page_no: int,
    image_path: str | Path,
    client: PatramClient,
    config: SandarbhConfig,
    raw_text_baseline: str = "",
) -> PageArtifact:
    """Parse one page image using Patram 1.5 OCR 3.0 + structured metadata JSON."""
    page_id = f"{doc_id}#p{page_no:03d}"
    img_str = str(image_path)

    md_text, lat_md = client.generate(
        OCR3_PAGE_PARSE_PROMPT,
        image_paths=[img_str],
        max_new_tokens=config.max_new_tokens_parse,
        prompt_tag=f"parse:{page_id}",
    )
    meta_raw, lat_meta = client.generate(
        OCR3_METADATA_JSON_PROMPT,
        image_paths=[img_str],
        max_new_tokens=config.max_new_tokens_meta,
        prompt_tag=f"meta:{page_id}",
    )
    meta_dict = extract_json_object(meta_raw)
    meta = PageMetadata(
        doc_id=doc_id,
        page_no=page_no,
        doc_type=str(meta_dict.get("doc_type", "unknown")),
        title=str(meta_dict.get("title", "")),
        date=str(meta_dict.get("date", "")),
        ref_no=str(meta_dict.get("ref_no", "")),
        language=str(meta_dict.get("language", "en")),
        issuing_body=str(meta_dict.get("issuing_body", "")),
        supersedes_ref=str(meta_dict.get("supersedes_ref", "")),
        entities=[str(e) for e in (meta_dict.get("entities") or []) if e],
        key_numbers=[
            {"label": str(k.get("label", "")), "value": str(k.get("value", ""))}
            for k in (meta_dict.get("key_numbers") or [])
            if isinstance(k, dict)
        ],
        is_readable=bool(meta_dict.get("is_readable", True)),
    )
    tables_md = extract_markdown_tables(md_text)
    lower_md = md_text.lower()
    abstained = (not meta.is_readable) or (
        len(md_text.strip()) < 25 and any(m in lower_md for m in _ABSTAIN_MARKERS)
    )
    return PageArtifact(
        page_id=page_id,
        doc_id=doc_id,
        page_no=page_no,
        image_path=img_str,
        markdown=md_text,
        tables_md=tables_md,
        raw_text_baseline=raw_text_baseline,
        metadata=meta,
        parse_latency_s=round(lat_md + lat_meta, 3),
        model_id=config.model_id,
        backend=client.backend,
        parse_abstained=abstained,
    )


def save_pages_jsonl(pages: list[PageArtifact], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for p in pages:
            fh.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")


def load_pages_jsonl(path: str | Path) -> list[PageArtifact]:
    in_path = Path(path)
    if not in_path.exists():
        return []
    pages: list[PageArtifact] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            pages.append(PageArtifact.from_dict(json.loads(line)))
    return pages
