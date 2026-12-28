"""Fair baseline and ablation pipeline builders over the same PageArtifact corpus."""

from __future__ import annotations

from dataclasses import dataclass, replace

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

    if name == "b7_scoped":
        variant = build_variant("b6_verified",pages,config,force_dense_fallback)
        variant.name = name
        variant.description = "B7: explicit document families and version-aware procurement evidence"
        return variant

    if name == "b6_verified":
        variant = build_variant("b5_adaptive", pages, config, force_dense_fallback)
        variant.name = name
        variant.description = "B6: adaptive routing, exact table evidence and one verification retry"
        variant.retriever.mode = "adaptive_v2"
        return variant

    if name == "b5_adaptive":
        chunks = [c for page in pages for c in build_atomic_chunks(page, config)]
        router = HybridRetriever(chunks, pages, config, mode="adaptive", force_dense_fallback=force_dense_fallback)
        return PipelineVariant(name, "B5: exact identifiers and capacities via BM25, otherwise hybrid",
                               router, config.enable_multi_image_qa, config.enable_conflict_check,
                               config.enable_amendment_expansion)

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
        cfg_rr = replace(config, enable_reranker=True)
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
    if getattr(client, "recording", None) is not None and not skip_generation:
        return client.recording.answer(variant.name, query, page_map, config)
    retrieved = variant.retriever.retrieve(
        query,
        top_k_pages=config.top_k_pages,
        enable_amendment_expansion=variant.amendment_expansion,
    )
    scoped = variant.name == "b7_scoped"
    if scoped:
        from .procurement import scope, resolve
        allowed = {p.page_id for p in scope(query, list(page_map.values()))}
        retrieved = [h for h in retrieved if h.page_id in allowed]
        if not skip_generation:
            resolved = resolve(query, retrieved, page_map)
            if resolved:
                return resolved
    if skip_generation:
        return AnswerResult(
            query=query,
            status="ANSWERED" if retrieved else "ABSTAIN",
            answer="[retrieval-only mode]",
            retrieved_pages=retrieved,
            mode=variant.name,
        )
    if scoped or variant.name == "b6_verified":
        from .evidence import lookup
        from .qa import _verify_citations
        from .conflict import detect_conflicts
        hit = lookup(query, [page_map[r.page_id] for r in retrieved])
        if hit and not detect_conflicts(retrieved, page_map, query=query):
            page, quote, answer = hit
            citations = _verify_citations([dict(doc_id=page.doc_id, page_no=page.page_no, quote=quote)],
                                           retrieved, page_map)
            if citations[0].verified_in_context:
                return AnswerResult(query, "ANSWERED", answer, citations, retrieved,
                                    mode=variant.name, json_valid=True, evidence_method="table")
    result = generate_grounded_answer(
        query=query,
        retrieved_pages=retrieved,
        page_map=page_map,
        client=client,
        config=config,
        multi_image=variant.multi_image,
        check_conflicts=variant.check_conflicts,
        mode_name=variant.name,
    )

    if variant.name not in {"b6_verified","b7_scoped"} or not retrieved:
        return result
    if result.json_valid and (result.status == "ABSTAIN" and not result.citations or
                              result.citations and all(c.verified_in_context for c in result.citations)):
        return result
    # Expand the candidate pool once. Keep the original question and verification rules.
    from copy import copy
    alternate = copy(variant.retriever)
    alternate.mode = "hybrid"
    pool = alternate.retrieve(query, top_k_pages=config.top_k_pages + 2,
                              enable_amendment_expansion=variant.amendment_expansion)
    if scoped:
        pool = [h for h in pool if h.page_id in allowed]
    retry = generate_grounded_answer(query, pool or retrieved, page_map, client, config,
                                     variant.multi_image, variant.check_conflicts, variant.name, repair=True)
    retry.retries = 1
    retry.latency_s += result.latency_s
    if any(not c.verified_in_context for c in retry.citations):
        retry.status = "ABSTAIN"
        retry.answer = "Could not verify every source quote after one retry."
    return retry
