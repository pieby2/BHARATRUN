"""Data schemas shared across ingestion, retrieval, verification, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

AnswerStatus = Literal["ANSWERED", "CONFLICT", "ABSTAIN"]


@dataclass
class PageMetadata:
    """Structured metadata extracted directly by Patram 1.5 OCR 3.0."""

    doc_id: str
    page_no: int
    doc_type: str = "unknown"
    title: str = ""
    date: str = ""
    ref_no: str = ""
    language: str = "en"
    issuing_body: str = ""
    supersedes_ref: str = ""
    entities: list[str] = field(default_factory=list)
    key_numbers: list[dict[str, str]] = field(default_factory=list)
    is_readable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageArtifact:
    """Parsed representation of one document page image."""

    page_id: str
    doc_id: str
    page_no: int
    image_path: str
    markdown: str
    tables_md: list[str] = field(default_factory=list)
    raw_text_baseline: str = ""
    metadata: PageMetadata = field(default_factory=lambda: PageMetadata(doc_id="", page_no=1))
    parse_latency_s: float = 0.0
    model_id: str = "bharatgenai/Patram1.5-7B"
    backend: str = "cache"
    parse_abstained: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["metadata"] = self.metadata.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PageArtifact":
        meta_raw = data.get("metadata") or {}
        meta = PageMetadata(
            doc_id=meta_raw.get("doc_id", data.get("doc_id", "")),
            page_no=int(meta_raw.get("page_no", data.get("page_no", 1))),
            doc_type=str(meta_raw.get("doc_type", "unknown")),
            title=str(meta_raw.get("title", "")),
            date=str(meta_raw.get("date", "")),
            ref_no=str(meta_raw.get("ref_no", "")),
            language=str(meta_raw.get("language", "en")),
            issuing_body=str(meta_raw.get("issuing_body", "")),
            supersedes_ref=str(meta_raw.get("supersedes_ref", "")),
            entities=[str(x) for x in meta_raw.get("entities", [])],
            key_numbers=list(meta_raw.get("key_numbers", [])),
            is_readable=bool(meta_raw.get("is_readable", True)),
        )
        return cls(
            page_id=data["page_id"],
            doc_id=data["doc_id"],
            page_no=int(data["page_no"]),
            image_path=data.get("image_path", ""),
            markdown=data.get("markdown", ""),
            tables_md=list(data.get("tables_md", [])),
            raw_text_baseline=data.get("raw_text_baseline", ""),
            metadata=meta,
            parse_latency_s=float(data.get("parse_latency_s", 0.0)),
            model_id=data.get("model_id", "bharatgenai/Patram1.5-7B"),
            backend=data.get("backend", "cache"),
            parse_abstained=bool(data.get("parse_abstained", False)),
            error=data.get("error"),
        )


@dataclass
class Chunk:
    """Atomic retrieval unit (text section or intact table block)."""

    chunk_id: str
    page_id: str
    doc_id: str
    page_no: int
    chunk_type: Literal["text", "table", "metadata", "fixed"]
    text: str
    section_header: str = ""
    date: str = ""
    ref_no: str = ""
    supersedes_ref: str = ""
    image_path: str = ""


@dataclass
class RetrievedItem:
    """Single retrieved chunk or page ranked by a retriever."""

    page_id: str
    doc_id: str
    page_no: int
    score: float
    chunk_id: str = ""
    chunk_type: str = "text"
    snippet: str = ""
    image_path: str = ""
    signals: dict[str, float] = field(default_factory=dict)


@dataclass
class Citation:
    """Grounded citation tied to an exact document page and quote."""

    doc_id: str
    page_no: int
    quote: str = ""
    verified_in_context: bool = False


@dataclass
class ConflictFinding:
    """Deterministic cross-document conflict alert."""

    topic: str
    doc_a: str
    page_a: int
    date_a: str
    value_a: str
    doc_b: str
    page_b: int
    date_b: str
    value_b: str
    resolution_hint: str


@dataclass
class AnswerResult:
    """Final grounded response returned to UI and evaluation harness."""

    query: str
    status: AnswerStatus
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved_pages: list[RetrievedItem] = field(default_factory=list)
    conflicts: list[ConflictFinding] = field(default_factory=list)
    latency_s: float = 0.0
    used_multi_image: bool = False
    raw_model_output: str = ""
    mode: str = "sandarbh"
    conflict_summary: str = ""
    json_valid: bool = True
    evidence_method: str = "model"
    retries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
