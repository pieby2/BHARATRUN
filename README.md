# Sandarbh — Evidence-Grounded Multi-Document Visual RAG over Patram 1.5

**Hackathon:** Patram Innovision Hackathon by BharatGen (HackerEarth)  
**Track:** Track 2 — *Read, then Retrieve* (Hugging Face open weights: [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B))  
**License:** Apache 2.0 (synthetic demo corpus: CC0-1.0, zero real PII)

---

## Why Naive RAG Fails on Indian Multi-Document Packets

Standard **"Patram OCR → fixed chunks → vector search → text LLM"** pipelines silently fail on three everyday Indian document cases:
1. **Split Tables & Exact IDs:** Fixed-window chunking cuts fee/EMD rows in half, and dense-only search misses exact circular codes like `SYN-DL-2026/11` or `RFP-GP-2026/88`.
2. **Stale Clauses (Silent Amendments):** When a 2026 amending circular or corrigendum overrides a 2025 Master Direction, naive top-K returns only one doc and answers confidently from the **outdated** rule.
3. **Unanswerable Trap Questions:** Text-only generation tends to guess instead of using **Patram 1.5's native Abstention**.

## How Sandarbh Works

1. **Direct Image Parsing (`Patram 1.5 OCR 3.0`):** Zero legacy OCR. Every page image is parsed into faithful Markdown with **intact GFM tables** plus structured JSON metadata (`doc_type`, `ref_no`, `supersedes_ref`, `date`, `entities`, `key_numbers`, `is_readable`).
2. **Structure-Aware Hybrid Indexing:**
   - Tables stay **atomic** (never split mid-row) alongside a compact metadata chunk.
   - **Unicode/Indic-safe BM25** (preserves Devanagari/Indic combining marks & hyphen/slash ref IDs) + **Multilingual Dense (`BAAI/bge-m3`)** fused via **Reciprocal Rank Fusion (RRF)** + ref/table boosts.
   - **Amendment / Corrigendum Link Expansion:** Automatically pulls superseding/superseded circular pages into the same context window.
   - Optional **`Qwen/Qwen3-Reranker-0.6B`** cross-encoder hook (`--enable_reranker`).
3. **Multi-Image Grounded Generation + Conflict Alert + Abstention:**
   - Feeds the **actual retrieved page images** back into Patram 1.5 `Ask Anything` mode (so numbers/tables are verified directly on pixels!).
   - Deterministic cross-document **conflict detector** compares `key_numbers` & `supersedes_ref` across retrieved docs.
   - Outputs strict JSON: `{"status": "ANSWERED | CONFLICT | ABSTAIN", "answer": ..., "citations": [...]}` with citation verification against context.

---

## Hardware Auto-Detection (Zero Manual Tweaking)

| Runtime | Auto-Detected Profile | Approx. VRAM |
| :--- | :--- | :--- |
| **Kaggle Free (2× Tesla T4, 30 GB)** *(Recommended)* | `float16` sharded across both GPUs (`device_map="auto"`, no quantization loss!) | ~8–10 GB / GPU |
| **Colab Free (1× Tesla T4, 15 GB)** | `4-bit NF4 bitsandbytes` (`float16` compute) | ~6–8 GB |
| **L4 / A10 / A100 (22 GB+)** | Native `bfloat16` (or `--backend vllm` OpenAI server) | ~16–18 GB |
| **CPU-only / Grading Replay** | `--backend cache` (replays cached JSONL outputs deterministically) | 0 GB |

> **Important:** `bharatgenai/Patram1.5-7B` is a **gated** Hugging Face repository. Accept the terms on its model card and export `HF_TOKEN` (or store it in Kaggle/Colab Secrets).

---

## Quickstart

### 1. Run on Kaggle (2×T4 — Best Free Option) or Colab (1×T4)
Open [`notebooks/sandarbh_kaggle_colab.ipynb`](notebooks/sandarbh_kaggle_colab.ipynb), enable GPU (**GPU T4 ×2** on Kaggle or **T4** on Colab), add `HF_TOKEN` as a Secret, and **Run All**.

### 2. Local Setup & Smoke Test (No GPU Required)
```bash
pip install -r requirements.txt
python scripts/build_synthetic_corpus.py --out_dir data/synthetic_corpus
python -m unittest tests/test_pipeline.py -v
```

### 3. Single-Command Reproducible Evaluation
```bash
# Live full evaluation on PII-free Indian multi-document packet (5 fair variants):
python eval.py --dataset synthetic --backend hf --out_dir outputs

# External public benchmark (ViDoRe TAT-DQA — CC BY 4.0 annotations, tables + finance):
python eval.py --dataset vidore --vidore_limit 40 --backend hf --out_dir outputs

# Instant zero-GPU deterministic replay from committed cache:
python eval.py --dataset synthetic --backend cache --out_dir outputs

# Test on ANY unseen public PDF folder:
python scripts/ingest_folder.py --corpus_dir path/to/public_pdfs --backend hf
```

Outputs are written to `outputs/eval_results_<dataset>.json` and `outputs/eval_report_<dataset>.md`.

### 4. Launch Side-by-Side Demo UI
```bash
streamlit run app.py
```

---

## Verified Live Results (`bharatgenai/Patram1.5-7B` on Kaggle `GPU T4 x2`, `float16`, `222` cached calls)

### 1. Track 2 Core Matrix — `4 Patram 1.5 Formats (+ Real Tesseract OCR) × 3 Chunkers`

| Output Format | Chunker | Chunks | Parse s/pg | R@1 | R@3 | R@5 | MRR | NDCG@5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tesseract_ocr` *(baseline)* | `element_atomic` | 18 | 0.9 | 0.396 | 0.854 | 1.000 | 0.745 | 0.809 |
| `plain_text` *(Patram 1.5)* | `element_atomic` | 22 | 23.3 | 0.396 | 0.948 | 1.000 | 0.760 | 0.821 |
| `markdown` *(Patram 1.5)* | `element_atomic` | 53 | 43.5 | 0.458 | 0.969 | 1.000 | 0.823 | 0.861 |
| **`html` *(Patram 1.5)*** | **`element_atomic`** | 57 | 43.6 | **0.583** | **1.000** | **1.000** | **0.896** | **0.923** |
| `json_structured` *(Patram 1.5)* | `element_atomic` | 40 | 42.3 | 0.521 | 0.969 | 1.000 | 0.865 | 0.892 |

*(Full 15-row table including `page_level` and `fixed_window` in [outputs/format_chunk_matrix.md](outputs/format_chunk_matrix.md).)*

### 2. Synthetic Indian Multi-Doc Suite v3 (10 pages, 20 queries, CC0-1.0, zero real PII)

| Variant | R@1 | R@3 | R@5 | MRR | NDCG@5 | Token F1 | Key-Fact | Cit Acc | Conflict | Abstain | JSON OK | Fails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_naive_text` | 0.646 | 0.750 | 0.750 | 0.875 | 0.778 | 0.390 | 0.573 | 0.786 | 0.400 | 1.000 | 1.000 | 9 |
| `b1_patram_dense` | 0.646 | 0.979 | 0.979 | 0.927 | 0.926 | 0.634 | 0.917 | 0.958 | **1.000** | 1.000 | 1.000 | 1 |
| `b2_hybrid_text` | 0.521 | **1.000** | **1.000** | 0.865 | 0.894 | **0.662** | 0.948 | 0.960 | 0.800 | 1.000 | 1.000 | 1 |
| `b3_sandarbh` | 0.521 | **1.000** | **1.000** | 0.865 | 0.894 | 0.543 | **0.979** | 0.958 | **1.000** | **1.000** | **1.000** | **0** |
| **`b4_sandarbh_rerank`** | **0.771** | **1.000** | **1.000** | **1.000** | **1.000** | 0.529 | 0.917 | **1.000** | **1.000** | **1.000** | **1.000** | **0** |

### 3. External Public Benchmark — `vidore/tatdqa_test` (40 DISTINCT Pages, CC BY 4.0 Annotations, Random `R@3 = 0.075`)

| Variant | R@1 | R@3 | R@5 | MRR | NDCG@5 | CPU Lat (s) | Fails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_patram_dense` | 0.700 | 0.850 | 0.850 | 0.775 | 0.795 | 0.225 | 6 |
| `b2_hybrid_text` | 0.675 | 0.875 | 0.875 | 0.771 | 0.798 | 0.231 | 5 |
| `b3_sandarbh` | 0.675 | 0.875 | 0.875 | 0.771 | 0.798 | 0.232 | 5 |
| `b4_sandarbh_rerank` | 0.800 | 0.875 | 0.875 | 0.838 | 0.847 | 8.531 | 5 |
| **`ablation_bm25_only`** | **0.875** | **0.925** | **0.925** | **0.900** | **0.906** | **0.001** | **3** |

*(Full honest analysis — including deictic ViDoRe failure modes — in [docs/SUBMISSION_WRITEUP.md](docs/SUBMISSION_WRITEUP.md).)*

---

## Evaluation Matrix (Fair Baselines)
- **`b0_naive_text`:** Digital text only (`pypdf`) → fixed chunks → dense retrieval → text QA (honestly misses scanned/degraded pages).
- **`b1_patram_dense`:** Patram 1.5 Markdown → fixed chunks → dense only → text-only QA.
- **`ablation_bm25_only`:** OCR 3.0 atomic tables → BM25 only (measures dense contribution).
- **`b2_hybrid_text`:** OCR 3.0 atomic tables → BM25 + `bge-m3` RRF → text-only QA (measures multi-image + conflict/abstention contribution).
- **`b3_sandarbh`:** Full Sandarbh pipeline (OCR 3.0 atomic tables + metadata + BM25 + `bge-m3` RRF + amendment expansion + Multi-Image Patram QA + Conflict Alert + Abstention).

---

## Data Safety & License Compliance
- **No PII:** Built-in corpus is 100% synthetic (zero real Aadhaar, PAN, bank, or medical records).
- **External Benchmark:** `vidore/tatdqa_test` (CC BY 4.0 annotations; underlying document licenses remain with original publishers). We explicitly avoid non-commercial-only datasets (`FUNSD`, `MMLongBench-Doc`, `OmniDocBench`) for commercial-ready framing.
- **No test-set training:** Zero fine-tuning or gradient updates performed.

## Open-Source Acknowledgments
- [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B) (Apache 2.0)
- [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) (MIT)
- [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) (optional, Apache 2.0)
- [`vidore/tatdqa_test`](https://huggingface.co/datasets/vidore/tatdqa_test) (CC BY 4.0 annotations)
