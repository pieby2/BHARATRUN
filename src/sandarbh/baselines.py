"""Fair baseline and ablation pipeline builders over the same PageArtifact corpus."""

from __future__ import annotations

from dataclasses import dataclass

from .config import SandarbhConfig
from .parser import build_atomic_chunks, split_fixed_chunks
from .patram_client import PatramClient
from .qa import generate_grounded_answer
from .retrieval import HybridRetriever
from .schemas import AnswerResult, Chunk, PageArtifact


@dataclass
class PipelineVariant:
    name: str
    description: str
    retriever: HybridRetriever
    multi_image: bool
    check_conflicts: bool
    amendment_expansion: bool


def _fixed_raw_chunks(pages: list[PageArtifact], config: SandarbhConfig, use_patram_md: bool) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in pages:
        src = p.markdown if use_patram_md else p.raw_text_baseline
        if not src.strip():
            # Keep empty marker for scanned pages so baseline honestly drops them instead of cheating.
            continue
        for i, piece in enumerate(
            split_fixed_chunks(src, size_chars=config.chunk_size_chars, overlap_chars=config.chunk_overlap_chars),
            start=1,
        ):
            chunks.append(
                Chunk(
                    chunk_id=f"{p.page_id}#raw{i}",
                    page_id=p.page_id,
                    doc_id=p.doc_id,
                    page_no=p.page_no,
                    chunk_type="fixed",
                    text=piece,
                    image_path=p.image_path,
                )
            )
    return chunks


def build_variant(
    name: str,
    pages: list[PageArtifact],
    config: SandarbhConfig,
    force_dense_fallback: bool = False,
) -> PipelineVariant:
    """Build one named baseline/ablation sharing the exact same corpus & top-K."""
    if name == "b0_naive_text":
        chunks = _fixed_raw_chunks(pages, config, use_patram_md=False)
        retr = HybridRetriever(chunks, pages, config, mode="dense", force_dense_fallback=force_dense_fallback)
        return PipelineVariant(
            name=name,
            description="B0: Digital text only (pypdf) -> fixed chunks -> dense retrieval -> text QA",
            retriever=retr,
            multi_image=False,
            check_conflicts=False,
            amendment_expansion=False,
        )

    if name == "b1_patram_dense":
        chunks = _fixed_raw_chunks(pages, config, use_patram_md=True)
        retr = HybridRetriever(chunks, pages, config, mode="dense", force_dense_fallback=force_dense_fallback)
        return PipelineVariant(
            name=name,
            description="B1: Patram 1.5 Markdown -> fixed chunks -> dense only -> text-only QA",
            retriever=retr,
            multi_image=False,
            check_conflicts=False,
            amendment_expansion=False,
        )

    if name == "b2_hybrid_text":
        chunks: list[Chunk] = []
        for p in pages:
            chunks.extend(build_atomic_chunks(p, config))
        retr = HybridRetriever(chunks, pages, config, mode="hybrid", force_dense_fallback=force_dense_fallback)
        return PipelineVariant(
            name=name,
            description="B2: Patram 1.5 OCR 3.0 atomic tables -> BM25+Dense RRF -> text-only QA",
            retriever=retr,
            multi_image=False,
            check_conflicts=False,
            amendment_expansion=False,
        )

    if name == "b3_sandarbh":
        chunks = []
        for p in pages:
            chunks.extend(build_atomic_chunks(p, config))
        retr = HybridRetriever(chunks, pages, config, mode="hybrid", force_dense_fallback=force_dense_fallback)
        return PipelineVariant(
            name=name,
            description=(
                "B3 (Sandarbh): OCR 3.0 atomic tables + metadata -> BM25+Dense RRF + "
                "amendment link expansion -> Multi-Image Patram QA + Conflict Alert + Abstention"
            ),
            retriever=retr,
            multi_image=config.enable_multi_image_qa,
            check_conflicts=config.enable_conflict_check,
            amendment_expansion=config.enable_amendment_expansion,
        )

    if name == "b4_sandarbh_rerank":
        chunks = []
        for p in pages:
            chunks.extend(build_atomic_chunks(p, config))
        cfg_rr = SandarbhConfig(**{**config.__dict__, "enable_reranker": True})
        retr = HybridRetriever(chunks, pages, cfg_rr, mode="hybrid", force_dense_fallback=force_dense_fallback)
        return PipelineVariant(
            name=name,
            description=(
                "B4 (Sandarbh + Rerank): OCR 3.0 atomic tables -> BM25+BGE-M3 RRF -> "
                f"{config.reranker_model_id} cross-encoder (CPU) + amendment links + Multi-Image QA"
            ),
            retriever=retr,
            multi_image=config.enable_multi_image_qa,
            check_conflicts=config.enable_conflict_check,
            amendment_expansion=config.enable_amendment_expansion,
        )

    if name == "ablation_bm25_only":
        chunks = []
        for p in pages:
            chunks.extend(build_atomic_chunks(p, config))
        retr = HybridRetriever(chunks, pages, config, mode="bm25", force_dense_fallback=True)
        return PipelineVariant(
            name=name,
            description="Ablation: OCR 3.0 atomic tables -> BM25 only (no dense)",
            retriever=retr,
            multi_image=False,
            check_conflicts=False,
            amendment_expansion=False,
        )

    raise ValueError(f"Unknown pipeline variant: {name}")


def run_query(
    variant: PipelineVariant,
    query: str,
    page_map: dict[str, PageArtifact],
    client: PatramClient,
    config: SandarbhConfig,
    skip_generation: bool = False,
) -> AnswerResult:
    """Execute retrieval + (optional) grounded generation for a single query."""
    retrieved = variant.retriever.retrieve(
        query,
        top_k_pages=config.top_k_pages,
        enable_amendment_expansion=variant.amendment_expansion,
    )
    if skip_generation:
        return AnswerResult(
            query=query,
            status="ANSWERED" if retrieved else "ABSTAIN",
            answer="[retrieval-only mode]",
            retrieved_pages=retrieved,
            mode=variant.name,
        )
    return generate_grounded_answer(
        query=query,
        retrieved_pages=retrieved,
        page_map=page_map,
        client=client,
        config=config,
        multi_image=variant.multi_image,
        check_conflicts=variant.check_conflicts,
        mode_name=variant.name,
    )
