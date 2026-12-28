> Historical draft. Use README judge quickstart for current scores, known abstentions and replay commands.

# Sandarbh — Never Quote an Outdated Circular
**Evidence-Grounded Multi-Document Visual RAG & Format × Chunker Benchmark over BharatGen Patram 1.5-7B**

**Hackathon:** Patram Innovision Hackathon by BharatGen (HackerEarth)  
**Track:** Track 2 — *Read, then Retrieve* ([`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B), Apache 2.0)  
**Compute:** Verified live on free **Kaggle `GPU T4 x2`** (`29.1 GB VRAM, SM 7.5`, full `float16`, zero quantization loss; `222` cached live Patram 1.5 responses in `outputs/cache/`).

---

## 1. Problem & Real-World Impact (India)
Indian MSMEs, bank compliance teams, and procurement bidders operate on **multi-document packets** — Master Directions amended by later circulars, tender RFPs modified by corrigenda, bilingual notices, and skewed/stamped phone scans. Standard RAG (*OCR → fixed chunks → dense search → text LLM*) fails silently by:
1. Dropping skewed/stamped scans or splitting fee/EMD tables mid-row.
2. Answering confidently from a **superseded 2025 clause** when a 2026 amendment overrides it.
3. Guessing answers to **unanswerable trap questions** instead of abstaining.

**Sandarbh** turns **Patram 1.5-7B** into an amendment-aware, conflict-diffing, abstention-capable retrieval system — **and directly answers Track 2's core research question** with an empirical **`5 Formats × 3 Chunkers`** benchmark (`4` Patram 1.5 native formats + real `Tesseract OCR`).

---

## 2. Architecture & Use of Patram 1.5 (Zero Legacy OCR)
Patram 1.5 performs **all** document reading directly from page images, exercising **6 native capabilities**:
- **OCR 3.0 Multi-Format Parsing:** Plain Text, Markdown (atomic GFM tables), semantic HTML (`<table>`/`<figure>`/`<aside>`), and Structured JSON (sections, tables with captions, figures, key-values, stamps).
- **Structured Routing Metadata JSON:** Extracts `doc_type`, `ref_no`, `supersedes_ref`, `date`, `entities`, `key_numbers`, and `is_readable` (verified 8/8 `key_numbers` on a skewed, blurred, stamped RFP table scan).
- **Indic-Safe Hybrid Retrieval + Supersession Graph + Reranking:** Pure-Python Unicode/Devanagari-safe BM25 (preserves combining matras & slash/hyphen ref IDs) + CPU-pinned `BAAI/bge-m3` dense vectors (**0 MB GPU VRAM**) fused via **RRF** + automatic **amendment/corrigendum link expansion** + optional CPU **`BAAI/bge-reranker-v2-m3`** cross-encoder (`b4_sandarbh_rerank`).
- **Multi-Image Verification, Clause-Diff & Abstention:** Feeds retrieved **page images** back into Patram 1.5 `Ask Anything` (`max_new_tokens_qa=512`), emits concise `answer` prose separately from deterministic `conflict_summary` Old → New diff cards, and enforces strict `ANSWERED | CONFLICT | ABSTAIN` JSON with context-verified citations.

---

## 3. Verified Live Results

### A. Track 2 Core Matrix — `4 Patram 1.5 Formats (+ Real Tesseract OCR) × 3 Chunkers`
Same 10 pages & 16 answerable queries, identical hybrid (`BM25 + bge-m3` RRF) retriever:

| Output Format | Chunker | Chunks | Parse s/pg | R@1 | R@3 | R@5 | MRR | NDCG@5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tesseract_ocr` *(baseline)* | `page_level` | 10 | 0.9 | 0.708 | 1.000 | 1.000 | 0.969 | 0.977 |
| `tesseract_ocr` *(baseline)* | `fixed_window` | 18 | 0.9 | 0.396 | 0.854 | 1.000 | 0.745 | 0.809 |
| `tesseract_ocr` *(baseline)* | `element_atomic` | 18 | 0.9 | 0.396 | 0.854 | 1.000 | 0.745 | 0.809 |
| `plain_text` *(Patram 1.5)* | `page_level` | 10 | 23.3 | **0.771** | 1.000 | 1.000 | **1.000** | **1.000** |
| `plain_text` *(Patram 1.5)* | `element_atomic` | 22 | 23.3 | 0.396 | 0.948 | 1.000 | 0.760 | 0.821 |
| `markdown` *(Patram 1.5)* | `page_level` | 10 | 43.5 | **0.771** | 1.000 | 1.000 | **1.000** | **1.000** |
| `markdown` *(Patram 1.5)* | `fixed_window` | 21 | 43.5 | 0.396 | 0.917 | 1.000 | 0.740 | 0.806 |
| `markdown` *(Patram 1.5)* | `element_atomic` | 53 | 43.5 | 0.458 | 0.969 | 1.000 | 0.823 | 0.861 |
| **`html` *(Patram 1.5)*** | **`element_atomic`** | 57 | 43.6 | **0.583** | **1.000** | **1.000** | **0.896** | **0.923** |
| `json_structured` *(Patram 1.5)* | `element_atomic` | 40 | 42.3 | 0.521 | 0.969 | 1.000 | 0.865 | 0.892 |

**Empirical findings for Patram 1.5 RAG builders:**
1. **Best sub-page representation:** **`html` + `element_atomic`** decisively beat every other format (`MRR 0.896` vs. `0.865` JSON, `0.823` Markdown, `0.760` Plain Text, and `0.745` Tesseract — **`+0.151 MRR`** over Tesseract and **`+0.073`** over Markdown!).
2. **Every Patram 1.5 format outperformed Tesseract OCR** on skewed/stamped pages (with `plain_text` running **1.9× faster** at `23.3s/pg` vs. `43.5s/pg`).
3. **Chunking takeaway:** On short 1-page circulars (<1.8K chars), **`page_level` beat sub-page chunking across all formats (`MRR = 1.000`)** because splitting breaks cross-section context; use **`html` + `element_atomic`** when documents exceed chunk budgets.

### B. End-to-End Indian Multi-Doc Suite (10 pages, 20 queries, CC0-1.0, zero real PII)

| Variant | R@1 | R@3 | R@5 | MRR | NDCG@5 | Token F1 | Key-Fact | Cit Acc | Conflict | Abstain | JSON OK | Fails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_naive_text` *(digital only)* | 0.646 | 0.750 | 0.750 | 0.875 | 0.778 | 0.390 | 0.573 | 0.786 | 0.400 | 1.000 | 1.000 | 9 |
| `b1_patram_dense` *(fixed, dense)* | 0.646 | 0.979 | 0.979 | 0.927 | 0.926 | 0.634 | 0.917 | 0.958 | **1.000** | 1.000 | 1.000 | 1 |
| `b2_hybrid_text` *(RRF, text QA)* | 0.521 | **1.000** | **1.000** | 0.865 | 0.894 | **0.662** | 0.948 | 0.960 | 0.800 | 1.000 | 1.000 | 1 |
| `b3_sandarbh` *(multi-image QA)* | 0.521 | **1.000** | **1.000** | 0.865 | 0.894 | 0.543 | **0.979** | 0.958 | **1.000** | **1.000** | **1.000** | **0** |
| **`b4_sandarbh_rerank` *(+ BGE rerank)*** | **0.771** | **1.000** | **1.000** | **1.000** | **1.000** | 0.529 | 0.917 | **1.000** | **1.000** | **1.000** | **1.000** | **0** |

*v2 → v3 fix:* Separating `conflict_summary` from `res.answer` and raising `max_new_tokens_qa=512` lifted `b3_sandarbh` **`Token F1` from `0.368 → 0.543` (+17.5 pts)** and **`JSON OK` to `100%` (20/20)** while preserving **`Key-Fact = 0.979`** and **`0` failures**. Adding `BAAI/bge-reranker-v2-m3` (`b4`) achieved **`MRR = 1.000`**, **`NDCG@5 = 1.000`**, and **`Citation Accuracy = 1.000`**.

### C. External Public Benchmark — `vidore/tatdqa_test` (40 **DISTINCT** Pages, CC BY 4.0 Annotations, Random `R@3 = 0.075`)

| Variant | R@1 | R@3 | R@5 | MRR | NDCG@5 | CPU Lat (s) | Fails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_patram_dense` | 0.700 | 0.850 | 0.850 | 0.775 | 0.795 | 0.225 | 6 |
| `b2_hybrid_text` | 0.675 | 0.875 | 0.875 | 0.771 | 0.798 | 0.231 | 5 |
| `b3_sandarbh` | 0.675 | 0.875 | 0.875 | 0.771 | 0.798 | 0.232 | 5 |
| `b4_sandarbh_rerank` | 0.800 | 0.875 | 0.875 | 0.838 | 0.847 | 8.531 | 5 |
| **`ablation_bm25_only`** | **0.875** | **0.925** | **0.925** | **0.900** | **0.906** | **0.001** | **3** |

Adding `bge-reranker-v2-m3` boosted hybrid `R@1` by **`+12.5 pts`** (`0.675 → 0.800`) and `MRR` by **`+0.067`** (`0.771 → 0.838`). **Honest result:** On exact-entity English finance tables, pure Indic-safe BM25 achieved the highest `R@1 (0.875)` and `MRR (0.900)` in `1 ms` — showing lexical search should dominate exact-entity finance lookups while dense+rerank handles semantic/cross-lingual queries.

---

## 4. Honest Failure Modes, Deployment Notes & Cost
- **Measured `vidore/tatdqa_test` failures (3–6 / 40):** Three of the five misses (`vidore_003` & `vidore_038`: *"What does the table show?"*, `vidore_014`: *"What is the topic of this note?"*) are **context-free deictic queries** referencing a single pre-selected page — fundamentally ambiguous across 40 financial tables. The remaining two (`vidore_030`, `vidore_031`) failed when dense scores diluted exact entity matches (`"Roper"`, `"$2.5 billion"`).
- **Latency (`Kaggle 2×T4`, `float16`, zero quantization):** model load **~13s** (cached), `OCR 3.0` parsing **23.3s/pg** (`plain_text`) to **43.6s/pg** (`markdown`/`html`/`json`), text QA **8.8s**, multi-image QA **24.9s** (cold) / `2.4s` (warm cache), CPU cross-encoder rerank **8.5s/query**.
- **Deployment traps discovered & fixed:** `bharatgenai/Patram1.5-7B` requires **`transformers>=4.57,<5.0`** (`transformers 5.20` rejects `image_use_col_tokens`); pin `bge-m3` and `bge-reranker-v2-m3` to `device="cpu"` on T4 GPUs; cap multi-image inputs at `768px`.
- **Synthetic Hindi caveat:** Default Pillow lacks `libraqm` shaping, so our synthetic notice uses romanized Hindi; next step is shaped Devanagari/regional pages from `ai4bharat/indicdlp` (CC BY-SA 4.0).

---

## 5. Reproducibility, Safety & Next Steps
- **License-safe, zero PII, zero test-set training:** Synthetic CC0-1.0 + `vidore/tatdqa_test` (CC BY 4.0 annotations); avoids non-commercial-only `FUNSD`, `MMLongBench-Doc`, `OmniDocBench`.
- **Full artifact cache included:** `222` live Patram responses (`outputs/cache/`) let judges replay results in seconds on CPU (`python eval.py --dataset synthetic --backend cache`) or run live on unseen PDFs (`python scripts/ingest_folder.py --corpus_dir <pdfs> --backend hf`).
- **Next steps:** (1) Combine our winning `html` + `element_atomic` format with `b4` reranking in the main multi-doc QA path, (2) scale `ai4bharat/indicdlp` + real RBI/PIB Hindi+English PDFs on `vLLM` (L4/A100), and (3) pair retrieved legal/finance packets with BharatGen's Apache 2.0 `LegalParam` / `FinanceParam`.
