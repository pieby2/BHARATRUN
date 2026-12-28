# Sandarbh | Final submission summary

## Problem and solution

Indian procurement notices frequently contain amended deadlines, quantities and prices. Sandarbh reads document images using BharatGen Patram 1.5-7B, combines lexical and semantic retrieval, tracks document references, and provides quotations and source pages for a human to verify. The v8 release adds scoped deadline interpretation, amendment chains, evidence checks and an exportable amendment impact report.

## Measured live GPU evidence (v5)

The archived Kaggle run used FP16 Patram 1.5-7B on dual Tesla T4 GPUs. It evaluated 20 original questions, a 200-question synthetic challenge across 40 pages (including 40 Hindi queries over English pages), and retrieval on 100 distinct external ViDoRe TAT-DQA pages.

| Challenge measure | Dense BGE-M3 | BM25 | B6 verified |
|---|---:|---:|---:|
| Recall@3 | 63.06% | 100% | 100% |
| Key-fact recall | 52.50% | 68.06% | 65.83% |
| Quote on correct page | 39.82% | 42.50% | 81.07% |
| Correct response type | 89/200 | 86/200 | 167/200 |

B6 identified all 40 expected conflicts and abstained on all 20 traps, with 28 additional false conflict alerts. External Recall@3 was 84/100 for B6 and BM25, and 76/100 for dense retrieval. BM25 led on external Recall@1. See V5_EVALUATION_RESULTS.md for complete metrics and limitations. The public [live report archive](../evidence/v5_live_reports.zip) contains unchanged evaluation reports and the environment manifest, extracted from the original recovered live-run output ZIP with SHA-256:

203ba7e15dc8e4f766c90a715a94b524263dad20a44c75fecb4c0af0a0da573c

## v7 follow-up (offline)

The audit reuses saved Patram page parses. Fresh local rule processing handled 140 of 200 challenge questions using BM25/character fallback. All 140 matched the expected response type and required fact strings, including all 40 comparisons with both values and source citations. The original subset matched one of two questions; a multi-part request requires manual review. This is a development-set result and is not a new full GPU benchmark. The remaining 60 challenge questions are outside the rule-subset result. Independent OCR and real-world evaluation are still needed.

## Reproduce and demo

Install the base requirements, then run:

    python -m unittest discover -s tests -v
    python evaluate.py --mode reproduce
    python -m streamlit run app.py

Select Tender version checks (B7) and Tender evidence. Inspect the original and amended pages, then export the impact report. The notebook Sandarbh_Kaggle_v7_fixed.ipynb and sandarbh_original_corpus.zip support a future GPU run with authorized Patram access. No GPU credentials are included.

## v8 CPU evaluation

The Failure analysis tab shows all 33 recorded challenge decision errors. The new text suite passed 12/12 synthetic deadline checks with linked metadata supplied directly. These are developer-written fixtures. RRF on saved lists scored 66/100 at rank one and 84/100 at rank three, below or tied with BM25. See Sandarbh_v8.pdf for the two-page submission and v8_results.json for the per-query evidence.

## Evaluation status

Live v5 evidence is complete. The full v7 GPU run was interrupted after the Kaggle GPU quota was exhausted; no fresh v7 GPU performance or accuracy claim is made. An interrupted run is not required to reproduce the offline audit. Live latency is not comparable across variants because of shared caches.

