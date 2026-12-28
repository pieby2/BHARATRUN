"""Sandarbh — 'Never Quote an Outdated Circular' (Patram Innovision Track 2).

Side-by-side Streamlit demo with:
1. Old -> Amended Visual Clause-Diff cards (separate from concise answer prose!)
2. Format x Chunker Lab (Plain Text vs. Markdown vs. HTML vs. JSON inspector + matrix chart)
3. Verified Benchmark Reports + Corpus Preview

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
import tempfile

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sandarbh.judge import dated_pages, highlighted_pdf, ingest, links
from sandarbh.baselines import build_variant, run_query  # noqa: E402
from sandarbh.config import SandarbhConfig, detect_hardware  # noqa: E402
from sandarbh.parser import load_pages_jsonl  # noqa: E402
from sandarbh.patram_client import PatramClient  # noqa: E402
from sandarbh.schemas import AnswerResult, PageArtifact  # noqa: E402

st.set_page_config(
    page_title="Sandarbh — Never Quote an Outdated Circular",
    page_icon=":material/policy:",
    layout="wide",
)

PRESET_QUERIES = [
    "Custom query",
    "What is the mandatory cooling-off period for digital loans across the 2025 Master Direction and the 2026 Amendment?",
    "What EMD is required for the 5 HP AC Submersible solar pump lot?",
    "What is the bid submission deadline and minimum annual turnover for RFP-GP-2026/88?",
    "How many 7.5 HP AC Submersible pumps are being procured and what is the unit ceiling cost and EMD?",
    "What capital subsidy percentage, maximum cap, and application window apply to Women SHGs under Gram Urja Micro-Grant 2026 (NOT-SHG-2026/19)?",
    "What is the maximum collateral LTV ratio permitted for commercial gold loans in SYN-DL-2026/11?",
    "What is the exact Aadhaar number of the Nodal Grievance Redressal Officer?",
]


def _load_demo_pages(cache_path: Path) -> tuple[list[PageArtifact], str]:
    if cache_path.exists():
        pages = load_pages_jsonl(cache_path)
        if pages:
            return pages, f"Live Patram 1.5 cached artifacts ({cache_path.name}, {len(pages)} pages)"
    return [], "No cached pages found"


def _status_badge(status: str) -> None:
    if status == "ANSWERED":
        st.badge("Answer", icon=":material/check_circle:", color="green")
    elif status == "CONFLICT":
        st.badge("Amendment / conflict caught", icon=":material/warning:", color="orange")
    else:
        st.badge("Abstained safely", icon=":material/block:", color="red")


def _render_clause_diff_cards(result: AnswerResult, page_map: dict[str, PageArtifact]) -> None:
    """Visual Old -> Amended clause-diff cards (with side-by-side page thumbnails)."""
    if not result.conflicts:
        return
    st.warning(f"{len(result.conflicts)} cross-document change(s) / conflict(s) detected", icon=":material/difference:")
    for c in result.conflicts[:3]:
        pa = page_map.get(f"{c.doc_a}#p{c.page_a:03d}")
        pb = page_map.get(f"{c.doc_b}#p{c.page_b:03d}")
        # Show earlier doc on the left when dates are available.
        if c.date_a and c.date_b and c.date_a > c.date_b:
            old_lbl, old_val, old_d, old_p = c.doc_b, c.value_b, c.date_b, pb
            new_lbl, new_val, new_d, new_p = c.doc_a, c.value_a, c.date_a, pa
        else:
            old_lbl, old_val, old_d, old_p = c.doc_a, c.value_a, c.date_a, pa
            new_lbl, new_val, new_d, new_p = c.doc_b, c.value_b, c.date_b, pb
        with st.container(border=True):
            st.markdown(f"**{c.topic}**  :orange-badge[Compare values]")
            dc1, dc2 = st.columns(2)
            with dc1:
                st.caption(f"Earlier: {old_lbl} ({old_d or 'undated'})")
                st.markdown(f"~~{old_val}~~")
                if old_p and old_p.image_path and Path(old_p.image_path).exists():
                    st.image(old_p.image_path, caption=f"{old_lbl} p.{old_p.page_no}", width=240)
            with dc2:
                st.caption(f"Later: {new_lbl} ({new_d or 'undated'})")
                st.markdown(f":green[**{new_val}**]")
                if new_p and new_p.image_path and Path(new_p.image_path).exists():
                    st.image(new_p.image_path, caption=f"{new_lbl} p.{new_p.page_no}", width=240)
            st.caption(c.resolution_hint)


def _render_result_panel(title: str, subtitle: str, result: AnswerResult, page_map: dict[str, PageArtifact]) -> None:
    with st.container(border=True):
        st.subheader(title)
        st.caption(subtitle)
        if result.answer == "[retrieval-only mode]":
            st.caption("Retrieval only. No answer generated.")
        else:
            _status_badge(result.status)
            st.write(result.answer)

        _render_clause_diff_cards(result, page_map)

        if result.citations:
            with st.expander(f"Source quotes ({len(result.citations)})", icon=":material/fact_check:"):
                for cit in result.citations:
                    badge = ":green-badge[Verified]" if cit.verified_in_context else ":gray-badge[Unverified]"
                    st.markdown(f"**{cit.doc_id}** p.{cit.page_no} {badge} — {cit.quote}")

        with st.expander(f"Retrieved pages ({len(result.retrieved_pages)})", icon=":material/layers:"):
            if result.retrieved_pages:
                cols = st.columns(min(3, len(result.retrieved_pages)))
                for i, item in enumerate(result.retrieved_pages):
                    col = cols[i % len(cols)]
                    p_obj = page_map.get(item.page_id)
                    with col:
                        if p_obj and p_obj.image_path and Path(p_obj.image_path).exists():
                            st.image(p_obj.image_path, caption=f"{item.doc_id} p.{item.page_no}", width="stretch")
                        st.caption("Recorded context" if item.chunk_type == "recorded" else f"Score {item.score:.4f} | {item.chunk_type}")
                        if item.signals:
                            st.caption(", ".join(f"{k}={v}" for k, v in item.signals.items()))


def _render_format_lab() -> None:
    st.subheader("Patram 1.5 format × chunker lab")
    st.caption(
        "Empirical comparison answering Track 2 directly: Plain Text vs. Markdown vs. HTML vs. Structured JSON "
        "(plus real Tesseract OCR baseline) across page-level, fixed-window, and element-atomic chunking."
    )
    mat_json = Path("outputs/format_chunk_matrix.json")
    if mat_json.exists():
        rows = json.loads(mat_json.read_text(encoding="utf-8"))
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch")
        if {"format", "chunker", "ndcg5"}.issubset(df.columns):
            chart_df = df.assign(combo=df["format"] + " / " + df["chunker"]).set_index("combo")[["r1", "r3", "mrr", "ndcg5"]]
            st.bar_chart(chart_df, width="stretch")
    else:
        st.caption("Run `sandarbh_kaggle_v3.ipynb` Cell 6 to generate `outputs/format_chunk_matrix.json`.")

    fmt_file = Path("outputs/cache/formats_synthetic.jsonl")
    if fmt_file.exists():
        recs = [json.loads(ln) for ln in fmt_file.open(encoding="utf-8") if ln.strip()]
        page_ids = sorted({r["page_id"] for r in recs})
        sel_pid = st.selectbox("Inspect same page across Patram 1.5 formats", options=page_ids)
        chosen = {r["format"]: r for r in recs if r["page_id"] == sel_pid}
        if chosen:
            tabs = st.tabs([f"`{f}`" for f in chosen])
            for tab, (fmt, rec) in zip(tabs, chosen.items()):
                with tab:
                    st.caption(f"Latency: {rec.get('latency_s', 0)}s | Chars: {len(rec.get('content', ''))}")
                    st.code(rec.get("content", "")[:4000], language="html" if fmt == "html" else ("json" if "json" in fmt else "markdown"))


def main() -> None:


    with st.sidebar:
        st.header("Settings")
        backend = st.selectbox(
            "Inference backend",
            options=["cache", "hf", "vllm", "mock"],
            index=0,
            help="Default 'cache' replays real Patram 1.5 responses captured on Kaggle 2xT4.",
        )
        hw = detect_hardware() if backend in ("hf", "vllm") else None
        vllm_url = st.text_input("vLLM endpoint", value="http://localhost:8000/v1")
        cache_file = st.text_input("Parsed pages JSONL", value="outputs/cache/pages_synthetic.jsonl")
        force_fallback = st.toggle("Offline dense fallback", value=(hw is None or hw.gpu_count == 0))
        skip_gen = st.toggle("Retrieval-only mode", value=False)
        use_rerank = st.toggle("Compare with BGE reranker (B4)", value=False)
        if hw:
            st.caption(hw.description)
        scoped = st.toggle("Tender version checks (B7)", value=False, disabled=use_rerank) and not use_rerank
        verified = scoped or st.toggle("Verified table lookup + one retry (B6)", disabled=use_rerank) and not use_rerank
        adaptive = verified or st.toggle("Adaptive retrieval (B5)", disabled=use_rerank) and not use_rerank
        cutoff = st.date_input("Include documents dated on or before", value=None)
        st.caption("The filter uses extracted document dates. Undated pages are excluded when filtering. Check effective dates separately.")
        uploads = st.file_uploader("Public or synthetic documents", type=["pdf","png","jpg","jpeg","webp"],
                                   accept_multiple_files=True)
        if uploads:
            st.caption("Up to 24 pages / 40 MB. HF processes locally. vLLM sends pages to the selected server.")
            if backend not in ("hf", "vllm"):
                st.info("Choose HF or vLLM to read new documents.")
            elif st.button("Read packet with Patram"):
                tmp = tempfile.TemporaryDirectory()
                try:
                    cfg = SandarbhConfig(backend=backend, vllm_url=vllm_url, cache_dir=tmp.name)
                    client = PatramClient(cfg)
                    with st.spinner("Reading pages and extracting references..."):
                        docs, sources = ingest(uploads, tmp.name, client, cfg)
                    st.session_state.packet = (tmp, docs, sources, client)
                except Exception as exc:
                    tmp.cleanup()
                    st.error(f"Could not read packet ({type(exc).__name__}). Check model access, page limits and format.")
                    return
        if "packet" in st.session_state and st.button("Clear packet"):
            st.session_state.pop("packet")[0].cleanup()
            st.rerun()
        st.caption("Sandarbh | Patram Innovision Track 2")

    st.title("Sandarbh — never quote an outdated circular")
    st.caption(
        "Built on BharatGen Patram 1.5-7B for Indian MSMEs, compliance teams, and tender bidders: "
        "reads messy multi-document packets directly as images, tracks amendments & corrigenda, surfaces Old -> New clause diffs, and abstains instead of guessing."
    )

    packet = st.session_state.get("packet")
    if packet:
        _, pages, sources, packet_client = packet
        source_label = "Active uploaded packet • " + ", ".join(sorted({p.doc_id for p in pages}))
    elif uploads:
        st.info("Read the uploaded packet or remove the files to return to the demo.")
        return
    else:
        pages, source_label = _load_demo_pages(Path(cache_file))
    pages = dated_pages(pages, cutoff)
    if not pages and cutoff:
        st.warning("No pages with a valid document date meet this cutoff.")
        return
    if links(pages):
        with st.expander("Amendment links from Patram metadata"):
            for original, newer, when in links(pages):
                st.text(f"{original} → {newer} ({when or 'undated'})")
    if not pages:
        st.error(
            f"No parsed pages found at `{cache_file}`. Extract `sandarbh_eval_outputs.zip` into `outputs/` first.",
            icon=":material/error:",
        )
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Indexed pages", len(pages))
    m2.metric("Documents", len({p.doc_id for p in pages}))
    m3.metric("Backend", backend.upper())
    st.caption(source_label)
    from sandarbh.evidence import relationships, rows
    edges = relationships(pages)
    if edges:
        with st.expander("Document relationships · original to amendment"):
            nodes = sorted({ref for edge in edges for ref in edge})
            graph = [f'n{i} [label={json.dumps(ref, ensure_ascii=False)}]' for i,ref in enumerate(nodes)]
            graph.extend(f'n{nodes.index(a)} -> n{nodes.index(b)}' for a,b in edges)
            st.graphviz_chart("digraph G { rankdir=LR; " + "; ".join(graph) + " }")

    tab_compare, tab_report, tab_lab, tab_eval, tab_corpus, tab_audit = st.tabs(
        [
            ":material/difference: Clause-diff query",
            "Tender evidence",
            ":material/table_chart: Format × chunker lab",
            ":material/analytics: Benchmark reports",
            ":material/folder: Corpus preview", "Failure analysis",
        ]
    )

    with tab_audit:
        audit_path=ROOT/"docs/v8_results.json"
        if audit_path.exists():
            audit=json.loads(audit_path.read_text("utf8"))
            st.subheader("Where the v5 decisions failed")
            st.caption("Recorded B6 results on 200 synthetic questions. These filters show incorrect response types only. Answer content can still be incomplete when the type is correct.")
            errors=audit["errors"]
            category=st.radio("Observed decision",["All","CONFLICT","ABSTAIN","ANSWERED"],horizontal=True)
            subset=[r for r in errors if category=="All" or r["Observed"]==category]
            st.metric("Matching errors",len(subset))
            st.dataframe(subset,hide_index=True)
            st.subheader("Which ranking found the page?")
            st.caption("100 external queries. Scores count hits. Fusion uses saved candidate lists with equal weights and k=60. BM25 ranked the most pages first.")
            st.dataframe(audit["scores"],hide_index=True)
            with st.expander("Inspect page ranks by query"):
                st.caption("Zero means the target is absent from the saved list.")
                st.dataframe(audit["ranks"],hide_index=True)
            st.subheader("Deadline checks on supplied text")
            st.caption("Hand-authored cases with explicit document links. No OCR or retrieval is tested.")
            st.dataframe(audit["checks"],hide_index=True)
            st.download_button("Download audit JSON",audit_path.read_bytes(),"v8_results.json","application/json")
        else:
            st.info("Run python scripts/audit_v8.py from the project directory to create the audit.")
    with tab_report:
        from sandarbh.procurement import report, scope, impact
        refs = sorted({p.metadata.ref_no for p in pages if p.metadata.ref_no})
        selected = st.selectbox("Tender or amendment reference", ["All documents"] + refs)
        family = pages if selected == "All documents" else scope(selected, pages)
        records = list(report(family))
        changes = list(impact(family)) if selected != "All documents" else []
        if changes:
            st.subheader("Amendment impact")
            st.dataframe([{k:v for k,v in item.items() if k!="Sources"} for item in changes],
                         hide_index=True)
            st.caption("Review revision means a change could not be confirmed. A blank value does not imply that a term stayed the same.")
            condition=st.selectbox("Compare source pages",[v["Condition"] for v in changes])
            item=next(v for v in changes if v["Condition"]==condition)
            left,right=st.columns(2)
            for col,amended in [(left,False),(right,True)]:
                with col:
                    st.markdown("**Amendments**" if amended else "**Original notice**")
                    shown=False
                    for source in item["Sources"]:
                        match=next((p for p in family if p.doc_id==source["document"] and p.page_no==source["page"]),None)
                        if not match or bool(match.metadata.supersedes_ref)!=amended:
                            continue
                        shown=True
                        st.caption(f"{match.metadata.ref_no} | page {match.page_no}")
                        st.code(source["quote"],language=None,wrap_lines=True)
                        if match.image_path and Path(match.image_path).is_file():
                            st.image(match.image_path,width="stretch")
                    if not shown:
                        st.caption("No matching source. Review the document before relying on this condition.")
            st.download_button("Download amendment report",json.dumps(dict(reference=selected,conditions=changes),
                               ensure_ascii=False,indent=2),"amendment_impact.json","application/json",on_click="ignore")
        elif selected=="All documents":
            st.caption("Select a reference to compare the original terms with linked revisions.")
        if records:
            st.caption("Extracted from parsed text. Check source rows and applicability before relying on a revision.")
            st.dataframe(records, hide_index=True)
            st.download_button("Download tender evidence",json.dumps(records, ensure_ascii=False,indent=2),
                               "tender_evidence.json","application/json",on_click="ignore")
        else:
            st.info("No supported procurement fields found. Review the source pages.")
    with tab_compare:
        preset = st.selectbox("Choose a real scenario", options=PRESET_QUERIES, index=0 if packet else 1)
        default_q = "" if preset == "Custom query" else preset
        query = st.text_input(
            "Ask across circulars, tenders, amendments, or test an unanswerable trap",
            value=default_q,
        )
        if st.button("Compare Naive RAG vs. Sandarbh", type="primary", icon=":material/play_arrow:") and query.strip():
            cfg = SandarbhConfig(backend=backend, vllm_url=vllm_url, cache_dir="outputs/cache")  # type: ignore[arg-type]
            page_map = {p.page_id: p for p in pages}
            right_name = "b7_scoped" if scoped else "b6_verified" if verified else "b4_sandarbh_rerank" if use_rerank else "b5_adaptive" if adaptive else "b3_sandarbh"
            modes = ("b1_patram_dense", right_name)
            if backend == "cache" and (adaptive or cutoff or packet):
                st.info("This configuration uses fresh retrieval only. Select HF or vLLM for generation.")
                skip_gen = True
            recorded = backend == "cache" and not skip_gen
            if recorded:
                from sandarbh.replay import Recording
                try:
                    if Path(cache_file).resolve() != (ROOT / "outputs/cache/pages_synthetic.jsonl").resolve():
                        raise LookupError
                    recording = Recording(cfg.cache_dir)
                    res_naive, res_sandarbh = [recording.answer(m, query, page_map, cfg) for m in modes]
                    st.info("Recorded Patram answers and original page order. Quote checks run now.")
                except (LookupError, ValueError, OSError):
                    st.warning("No matching recording. Showing fresh retrieval only. Choose HF or vLLM for a new answer.")
                    skip_gen = True
            if not recorded or skip_gen:
                if packet:
                    if not skip_gen and (backend != packet_client.backend or vllm_url != packet_client.config.vllm_url):
                        st.warning("Use the packet's original backend and endpoint or read the packet again.")
                        return
                    client = packet_client
                    cfg = client.config
                else:
                    client = PatramClient(cfg)
                with st.spinner("Retrieving evidence..."):
                    variants = [build_variant(m, pages, cfg, force_dense_fallback=force_fallback) for m in modes]
                    if use_rerank and variants[1].retriever._reranker is None:
                        st.warning("Reranker unavailable. Showing hybrid retrieval without reranking.")
                    res_naive, res_sandarbh = [run_query(v, query, page_map, client, cfg, skip_generation=skip_gen)
                                               for v in variants]

            local = None
            if scoped and skip_gen and backend == "cache":
                from sandarbh.procurement import resolve
                local = resolve(query,res_sandarbh.retrieved_pages,page_map)
                if local:
                    res_sandarbh = local
                    st.info("B7 used only the parsed pages, without model generation.")
            col_l, col_r = st.columns(2)
            with col_l:
                _render_result_panel(
                    "B1 — Naive Patram dense RAG",
                    "Fixed chunks + dense only + no amendment links + no diff card",
                    res_naive,
                    page_map,
                )
            with col_r:
                _render_result_panel(
                    ("Sandarbh B7" if scoped else "Sandarbh B6" if verified else "Sandarbh B5 • Adaptive" if adaptive else "Sandarbh B4 + rerank" if use_rerank else "Sandarbh B3"),
                    "OCR 3.0 atomic tables + Indic BM25/BGE-M3 RRF + amendment links + multi-image QA + clause diff",
                    res_sandarbh,
                    page_map,
                )

            if not skip_gen and not recorded:
                st.caption(f"Evidence method {res_sandarbh.evidence_method} · retries {res_sandarbh.retries} · generation {res_sandarbh.latency_s:.2f}s")
            for cit in res_sandarbh.citations:
                if not cit.verified_in_context:
                    continue
                with st.expander(f"Matched evidence • {cit.doc_id} • page {cit.page_no}"):
                    st.text(cit.quote)
                    page = page_map.get(f"{cit.doc_id}#p{cit.page_no:03d}")
                    if page:
                        for headers, values, raw in rows(page.markdown):
                            if raw == cit.quote:
                                st.table([{"Column": h, "Source value": v} for h,v in zip(headers, values)])
                    image = None
                    if packet and cit.doc_id in sources:
                        try:
                            image = highlighted_pdf(sources[cit.doc_id], cit.page_no, cit.quote)
                        except Exception:
                            image = None
                    if image is not None:
                        st.image(image, caption="Exact match in the PDF text layer")
                    elif page and Path(page.image_path).is_file():
                        st.image(page.image_path, caption="Full page. No unique PDF text coordinates available.")
            st.download_button(
                "Download evidence and citation checks",
                data=json.dumps({"source": "recorded" if recorded and not skip_gen else
                                 "B7 parsed evidence" if local else "retrieval only" if skip_gen else backend,
                                 "baseline": res_naive.to_dict(), "sandarbh": res_sandarbh.to_dict()},
                                ensure_ascii=False, indent=2),
                file_name="sandarbh_evidence.json", mime="application/json", on_click="ignore",
            )

    with tab_lab:
        _render_format_lab()

    with tab_eval:
        highlights = ROOT / "docs" / "V5_HIGHLIGHTS.md"
        if highlights.is_file():
            st.markdown(highlights.read_text(encoding="utf8"))
            st.divider()
            st.subheader("Earlier experiments")
        report_files = sorted(Path("outputs").glob("*.md"))
        if not report_files:
            st.caption("No Markdown reports found yet under `outputs/`.")
        else:
            st.info("Historical runs. For current quote checks, run the offline evaluation in README.")
            for rf in report_files:
                with st.expander(rf.name, expanded=False):
                    st.markdown(rf.read_text(encoding="utf-8"))

    with tab_corpus:
        doc_filter = st.selectbox("Filter document", options=["All"] + sorted({p.doc_id for p in pages}))
        for p in [x for x in pages if doc_filter == "All" or x.doc_id == doc_filter]:
            with st.container(border=True):
                c_img, c_txt = st.columns([1, 2])
                with c_img:
                    if p.image_path and Path(p.image_path).exists():
                        st.image(p.image_path, caption=f"{p.doc_id} p.{p.page_no}", width="stretch")
                with c_txt:
                    st.markdown(f"**{p.doc_id} — Page {p.page_no}**")
                    st.caption(
                        f"Ref: {p.metadata.ref_no or 'n/a'} | Date: {p.metadata.date or 'n/a'} | "
                        f"Supersedes: {p.metadata.supersedes_ref or 'none'}"
                    )
                    st.text(p.markdown[:900])


if __name__ == "__main__":
    main()
