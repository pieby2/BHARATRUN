"""Grounded multi-image QA generator, citation verifier, and abstention gate."""

from __future__ import annotations

from .config import SandarbhConfig
from .conflict import detect_conflicts
from .parser import extract_json_object
from .patram_client import PatramClient
from .prompts import build_qa_prompt
from .schemas import AnswerResult, AnswerStatus, Citation, PageArtifact, RetrievedItem

_ABSTAIN_PHRASES = (
    "i don't know",
    "not mentioned",
    "not provided",
    "no information",
    "cannot be determined",
    "insufficient evidence",
    "not found in the",
    "missing from",
)


def _normalize_for_match(text: str) -> str:
    return " ".join(text.lower().split())


def _verify_citations(
    raw_citations: list[dict],
    retrieved_pages: list[RetrievedItem],
    page_map: dict[str, PageArtifact],
    baseline: bool = False,
) -> list[Citation]:
    allowed = {(r.doc_id, r.page_no): page_map.get(r.page_id) for r in retrieved_pages}
    verified: list[Citation] = []
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        doc_id = str(item.get("doc_id", "")).strip()
        try:
            page_no = int(item["page_no"])
        except (KeyError, TypeError, ValueError):
            continue
        quote = item.get("quote")
        quote = quote.strip() if isinstance(quote, str) else ""
        page_obj = allowed.get((doc_id, page_no))
        in_ctx = False
        if page_obj and quote and not page_obj.parse_abstained:
            import re
            needle = _normalize_for_match(quote)
            source = page_obj.raw_text_baseline if baseline else page_obj.markdown
            in_ctx = bool(re.search(r"(?<![\w.,])" + re.escape(needle) + r"(?!\w|[.,]\d)",
                                    _normalize_for_match(source)))
        verified.append(
            Citation(
                doc_id=doc_id,
                page_no=page_no,
                quote=quote,
                verified_in_context=in_ctx,
            )
        )
    return verified


def generate_grounded_answer(
    query: str,
    retrieved_pages: list[RetrievedItem],
    page_map: dict[str, PageArtifact],
    client: PatramClient,
    config: SandarbhConfig,
    multi_image: bool = True,
    check_conflicts: bool = True,
    mode_name: str = "sandarbh",
    repair: bool = False,
) -> AnswerResult:
    """Synthesize a cited, conflict-aware, abstention-capable answer via Patram 1.5."""
    if not retrieved_pages:
        return AnswerResult(
            query=query,
            status="ABSTAIN",
            answer="No relevant document pages were retrieved for this question.",
            retrieved_pages=[],
            mode=mode_name,
        )

    conflicts = detect_conflicts(retrieved_pages, page_map, query=query) if check_conflicts else []

    manifest: list[tuple[str, int, str]] = []
    image_paths: list[str] = []
    excerpt_blocks: list[str] = []
    for idx, item in enumerate(retrieved_pages, start=1):
        p = page_map.get(item.page_id)
        if p is None:
            continue
        manifest.append((p.doc_id, p.page_no, p.metadata.date))
        if p.image_path:
            image_paths.append(p.image_path)
        body = p.markdown if mode_name != "b0_naive_text" else (p.raw_text_baseline or p.markdown)
        excerpt_blocks.append(
            f"--- Excerpt {idx} (doc_id={p.doc_id}, page_no={p.page_no}, date={p.metadata.date or 'unknown'}) ---\n"
            f"{body[:1800]}"
        )

    use_images = bool(multi_image and image_paths)
    prompt = build_qa_prompt(
        question=query,
        page_manifest_entries=manifest,
        excerpts_text="\n\n".join(excerpt_blocks),
        multi_image=use_images,
    )
    if repair:
        prompt += "\nRecheck every quote. Copy complete data rows verbatim, without merging headers. Abstain if unsupported."
    raw_out, latency = client.generate(
        prompt,
        image_paths=image_paths if use_images else None,
        max_new_tokens=config.max_new_tokens_qa,
        prompt_tag=f"qa:{mode_name}:{query[:40]}",
    )

    parsed = extract_json_object(raw_out)
    json_valid = (parsed.get("status") in ("ANSWERED", "CONFLICT", "ABSTAIN")
                  and isinstance(parsed.get("answer"), str) and bool(parsed["answer"].strip())
                  and isinstance(parsed.get("citations"), list)
                  and all(isinstance(c, dict) and isinstance(c.get("doc_id"), str)
                          and type(c.get("page_no")) is int and isinstance(c.get("quote"), str)
                          for c in parsed["citations"]))
    raw_status = str(parsed.get("status", "")).upper().strip()
    answer = str(parsed.get("answer", raw_out)).strip()
    citations = _verify_citations(parsed["citations"] if json_valid else [], retrieved_pages, page_map, mode_name == "b0_naive_text")

    if raw_status in {"ANSWERED", "CONFLICT", "ABSTAIN"}:
        status: AnswerStatus = raw_status  # type: ignore[assignment]
    elif any(phrase in answer.lower() for phrase in _ABSTAIN_PHRASES):
        status = "ABSTAIN"
    elif conflicts:
        status = "CONFLICT"
    else:
        status = "ANSWERED"

    # Keep res.answer concise (do NOT hurt Token F1 with boilerplate!); expose structured conflict_summary separately.
    conflict_summary = ""
    if conflicts:
        conflict_summary = " | ".join(
            f"Conflict on '{c.topic}': {c.doc_a} ({c.date_a or 'undated'})={c.value_a} vs. "
            f"{c.doc_b} ({c.date_b or 'undated'})={c.value_b} ({c.resolution_hint})"
            for c in conflicts[:3]
        )
        if status == "ANSWERED":
            status = "CONFLICT"
            answer = "Conflicting values found. Review both sources before relying on either value."

    if not json_valid or (status != "ABSTAIN" and not any(c.verified_in_context for c in citations)):
        status = "ABSTAIN"
        answer = "The response lacks a valid, matching source quote. Check the retrieved pages."

    return AnswerResult(
        query=query,
        status=status,
        answer=answer,
        citations=citations,
        retrieved_pages=retrieved_pages,
        conflicts=conflicts,
        latency_s=latency,
        used_multi_image=use_images,
        raw_model_output=raw_out,
        mode=mode_name,
        conflict_summary=conflict_summary,
        json_valid=json_valid,
    )
