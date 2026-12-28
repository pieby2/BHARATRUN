# Sandarbh | Evidence-grounded document retrieval

**Patram Innovision Hackathon · BharatGen · Track 2 — Read, then retrieve**

Which tender deadline or deposit still applies when a later corrigendum changes it? Sandarbh helps Indian suppliers, procurement teams and compliance reviewers find the relevant document version, inspect quotations and page evidence, and review ambiguous conditions before acting.

[Two-page technical report](docs/Sandarbh_v8.pdf) · [Results and limitations](docs/FINAL_SUBMISSION.md) · [Demo script](docs/DEMO_SCRIPT.md) · [Live GPU reports](evidence/v5_live_reports.zip) · [Data sources](docs/DATA_SOURCES.md)

## Try the demo without a GPU

Clone or download this repository, enter its root and use Python 3.11.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

1. In Settings choose **cache** with the default toggles. In **Clause-diff query**, select the EMD question for the 5 HP AC Submersible solar pump lot and click **Compare Naive RAG vs. Sandarbh**. The saved Patram comparison displays the revised deposit of Rs 38,000 versus Rs 45,000 and verifies the emitted quotes against the recorded parse.
2. In **Tender evidence**, choose **RFP-GP-2026/88** and **bid deadline**. Compare the original (5 July 2026, 17:00 IST) and amended (20 July 2026, 17:00 IST) pages and download the JSON amendment report. The updated resolver recognizes explicitly dated references and checks original/revised table rows. Terms without confirmed revisions require review.
3. In **Benchmark reports**, inspect the historical results. In **Failure analysis**, see the 33 B6 decision errors, external rank comparison and v8 text fixtures.

Cache mode displays recorded historical answers and performs local verification. Procurement rules can also use already parsed pages. No new model inference is claimed in this demo.

## Pipeline

```mermaid
flowchart TD
    A[PDF or page images] --> B[Patram 1.5-7B]
    B --> C[Structured text and metadata]
    C --> D[Atomic tables and retrieval]
    D --> E[Amendment links]
    E --> F[Scoped rule or generated answer]
    F --> G[Quote checks and source pages]
    G --> H[Answer, conflict or manual review]
```

The full model path sends page images to Patram. It parses Markdown and extracts document metadata. Tables stay intact in the index. Unicode-aware BM25 and BGE-M3 dense search provide candidate pages. Amendment links expand the context. Scoped rules resolve supported deadlines and exact table fields. Other questions can use Patram with retrieved images and one verification retry. Reviewers inspect original documents and source quotes before relying on a result.

## Measured live v5 results

GPU: dual Tesla T4, Patram 1.5-7B in FP16. The challenge has 200 synthetic questions on 40 pages, including 40 Hindi queries about English documents and 20 unanswerable traps. An additional 20-question original suite and 100-query ViDoRe TAT-DQA external retrieval run were completed.

| Challenge variant | Recall@3 | Key-fact recall | Quote + gold page | Correct status |
|---|---:|---:|---:|---:|
| Dense BGE-M3 | 63.06% | 52.50% | 39.82% | 89/200 |
| BM25 | 100% | 68.06% | 42.50% | 86/200 |
| B3 hybrid | 100% | 62.78% | 73.77% | 159/200 |
| B5 adaptive | 100% | 65.00% | 76.79% | 149/200 |
| B6 verified | 100% | 65.83% | 81.07% | 167/200 |

B6 caught 40/40 expected conflicts and abstained on 20/20 traps. It raised 28 additional false alerts; status accuracy was 83.5%. BM25 recovered more required facts and ranked the external target first more often. A matching quote confirms presence in the parsed context but does not guarantee that every claim is right. Timings are confounded by shared response caches.

| External retrieval (100 queries) | Recall@1 | Recall@3 |
|---|---:|---:|
| Dense | 57% | 76% |
| BM25 | 69% | 84% |
| B6 verified | 51% | 84% |
| v8 RRF over archived BM25 + dense rankings | 66% | 84% |

The fusion row is a CPU experiment over saved limited candidate lists. External QA correctness was not measured. [Detailed live evaluation](docs/V5_EVALUATION_RESULTS.md) · [v8 audit results](docs/v8_results.json)

## v8 follow-up and limits

On the frozen Patram parses, fresh local retrieval and version-aware B7 rules handled 140 of 200 familiar challenge cases. All 140 matched expected status and required fact strings, including 40 comparisons with both values and the linked citations. One of two original cases handled matched. The rules were developed after inspecting failures on the challenge, so this is development-set evidence. The separate 12 developer-authored text checks all passed. They supply links and parsed text directly and do not test OCR, retrieval or independent public scans. The v7 full GPU run was interrupted. The remaining 60 challenge cases are outside the rules-only result. Independent public-document evaluation and fresh end-to-end v8 inference remain next steps.

## Reproduce the results

```bash
python -m unittest discover -s tests -v
python evaluate.py --mode reproduce
```

The single evaluation command checks recorded predictions and citations, recomputes benchmark scores, and runs the v8 experiments. It runs on CPU with the bundled data. The public live report archive contains unchanged original GPU reports and the environment manifest. See [data provenance](docs/DATA_SOURCES.md).

For fresh end-to-end inference, install `requirements-gpu.txt` in a CUDA environment and authorize access to [Patram](https://huggingface.co/bharatgenai/Patram1.5-7B) via HF_TOKEN stored as a secret. Use `python evaluate.py --mode live` or the [Kaggle fixed notebook](notebooks/Sandarbh_Kaggle_v7_fixed.ipynb) with [its original corpus ZIP](notebooks/sandarbh_original_corpus.zip). This can take several hours. The older notebook snapshots preserve historical methods but their embedded payloads may exceed Kaggle's editor size limit. Use the fixed notebook for future execution.

## Submission contents

- [Report (2 pages)](docs/Sandarbh_v8.pdf)
- [Timed demo narration](docs/DEMO_SCRIPT.md)
- [Submit checklist](docs/SUBMIT.md)
- [Evaluation script](evaluate.py), [tests](tests), [saved rankings and labels](data/v5_audit.zip)
- [Source code](src/sandarbh) and dashboard [app.py](app.py)

Code: Apache-2.0. Synthetic corpus: CC0-1.0. External benchmark: ViDoRe TAT-DQA (CC BY 4.0), see [data sources](docs/DATA_SOURCES.md). Model weights and external assets retain their original terms.
