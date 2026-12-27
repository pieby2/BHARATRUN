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
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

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
        st.badge("Grounded answer", icon=":material/check_circle:", color="green")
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
            st.markdown(f"**{c.topic}**  :orange-badge[Superseded clause]")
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
        _status_badge(result.status)
        st.write(result.answer)

        _render_clause_diff_cards(result, page_map)

        if result.citations:
            with st.expander(f"Verified citations ({len(result.citations)})", icon=":material/fact_check:"):
                for cit in result.citations:
                    badge = ":green-badge[Verified]" if cit.verified_in_context else ":gray-badge[Unverified]"
                    st.markdown(f"**{cit.doc_id}** p.{cit.page_no} {badge} — {cit.quote}")

        with st.expander(f"Retrieved pages ({len(result.retrieved_pages)})", icon=":material/layers:"):
            if result.retrieved_pages:
                cols = st.columns(min(3, len(result.retrieved_pages)))
                for col, item in zip(cols, result.retrieved_pages[:3]):
                    p_obj = page_map.get(item.page_id)
                    with col:
                        if p_obj and p_obj.image_path and Path(p_obj.image_path).exists():
                            st.image(p_obj.image_path, caption=f"{item.doc_id} p.{item.page_no}", width="stretch")
                        st.caption(f"Score {item.score:.4f} | {item.chunk_type}")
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
    hw = detect_hardware()

    with st.sidebar:
        st.header("Settings")
        backend = st.selectbox(
            "Inference backend",
            options=["cache", "hf", "vllm", "mock"],
            index=0,
            help="Default 'cache' replays real Patram 1.5 responses captured on Kaggle 2xT4.",
        )
        vllm_url = st.text_input("vLLM endpoint", value="http://localhost:8000/v1")
        cache_file = st.text_input("Parsed pages JSONL", value="outputs/cache/pages_synthetic.jsonl")
        force_fallback = st.toggle("Offline dense fallback", value=(hw.gpu_count == 0))
        skip_gen = st.toggle("Retrieval-only mode", value=False)
        use_rerank = st.toggle("Compare with BGE reranker (B4)", value=False)
        st.caption(f"Hardware: {hw.description}")
        st.caption("Sandarbh v3 | Patram Innovision Track 2")

    st.title("Sandarbh — never quote an outdated circular")
    st.caption(
        "Built on BharatGen Patram 1.5-7B for Indian MSMEs, compliance teams, and tender bidders: "
        "reads messy multi-document packets directly as images, tracks amendments & corrigenda, surfaces Old -> New clause diffs, and abstains instead of guessing."
    )

    pages, source_label = _load_demo_pages(Path(cache_file))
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

    tab_compare, tab_lab, tab_eval, tab_corpus = st.tabs(
        [
            ":material/difference: Clause-diff query",
            ":material/table_chart: Format × chunker lab",
            ":material/analytics: Benchmark reports",
            ":material/folder: Corpus preview",
        ]
    )

    with tab_compare:
        preset = st.selectbox("Choose a real scenario", options=PRESET_QUERIES, index=1)
        default_q = "" if preset == "Custom query" else preset
        query = st.text_input(
            "Ask across circulars, tenders, amendments, or test an unanswerable trap",
            value=default_q,
        )
        if st.button("Compare Naive RAG vs. Sandarbh", type="primary", icon=":material/play_arrow:") and query.strip():
            cfg = SandarbhConfig(backend=backend, vllm_url=vllm_url, cache_dir="outputs/cache")  # type: ignore[arg-type]
            client = PatramClient(cfg)
            page_map = {p.page_id: p for p in pages}
            right_name = "b4_sandarbh_rerank" if use_rerank else "b3_sandarbh"

            with st.spinner("Retrieving evidence and verifying amendments..."):
                v_naive = build_variant("b1_patram_dense", pages, cfg, force_dense_fallback=force_fallback)
                v_sandarbh = build_variant(right_name, pages, cfg, force_dense_fallback=force_fallback)
                res_naive = run_query(v_naive, query, page_map, client, cfg, skip_generation=skip_gen)
                res_sandarbh = run_query(v_sandarbh, query, page_map, client, cfg, skip_generation=skip_gen)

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
                    "Sandarbh (proposed)" + (" + rerank" if use_rerank else ""),
                    "OCR 3.0 atomic tables + Indic BM25/BGE-M3 RRF + amendment links + multi-image QA + clause diff",
                    res_sandarbh,
                    page_map,
                )

    with tab_lab:
        _render_format_lab()

    with tab_eval:
        report_files = sorted(Path("outputs").glob("*.md"))
        if not report_files:
            st.caption("No Markdown reports found yet under `outputs/`.")
        else:
            for rf in report_files:
                with st.expander(rf.name, expanded=(rf.name in {"eval_report_synthetic.md", "format_chunk_matrix.md", "eval_report_vidore.md"})):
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
