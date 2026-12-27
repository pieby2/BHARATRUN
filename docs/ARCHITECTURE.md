# Sandarbh — Architecture & Failure-Analysis Notes

```mermaid
flowchart LR
    PDF["PDF / Scan Images"] --> IMG["pypdfium2 Page PNGs"]
    IMG --> P1["Patram 1.5 OCR 3.0 (Markdown + Atomic Tables)"]
    IMG --> P2["Patram 1.5 Metadata JSON (ref_no, supersedes_ref, date, key_numbers)"]
    P1 --> CHK["Atomic Chunker (Tables Never Split)"]
    P2 --> CHK
    CHK --> BM25["Indic-Safe BM25 (Keeps Matras & Ref IDs)"]
    CHK --> DENSE["Multilingual Dense (BAAI/bge-m3)"]
    BM25 --> RRF["RRF Fusion + Ref/Table Boost"]
    DENSE --> RRF
    RRF --> EXP["Amendment / Corrigendum Link Expansion"]
    EXP --> TOPK["Top-K Retrieved Page Images + Excerpts"]
    TOPK --> CONF["Deterministic Cross-Doc Conflict Detector"]
    TOPK --> QA["Patram 1.5 Multi-Image Ask Anything + Abstention"]
    CONF --> OUT["Structured JSON: ANSWERED | CONFLICT | ABSTAIN + Verified Citations"]
    QA --> OUT
```

## Key Design Decisions

1. **Why not `FlagEmbedding`?**
   `FlagEmbedding` frequently pins older `transformers` versions that break `bharatgenai/Patram1.5-7B` (`transformers>=4.57.x`). Using `sentence-transformers` cleanly keeps one dependency tree.
2. **Why `float16` on Kaggle `2×T4` instead of `bfloat16`?**
   Tesla T4 (SM 7.5) has no native `bfloat16` Tensor Cores. Splitting `Patram1.5-7B` across two T4 GPUs in `float16` via `device_map="auto"` gives **zero quantization loss** (~8 GB/GPU) and much faster throughput than simulated `bf16`.
3. **Why multi-image verification after text+table retrieval?**
   OCR text loses visual alignment on complex tables, rubber stamps, and handwritten edits. Passing the actual top-K page images back into Patram 1.5 lets the model verify exact digits and detect `[UNREADABLE]` regions directly from pixels.
4. **Honest known limitations (document these after your Kaggle run!):**
   - Multi-image prompts incur higher latency and must be capped (`max_px=768–960`) on 15 GB T4 GPUs.
   - Deterministic conflict detection relies on Patram 1.5 extracting comparable `key_numbers` labels (synonymous metrics like `"cooling period"` vs `"exit window"` can be missed if wording differs sharply).
   - Pure-text synthetic scans with system Latin fallback fonts do not fully stress low-resource Indic conjuncts (pair your report with real public bilingual PDFs or `ai4bharat/indicdlp` pages if time allows!).
   - Free T4 4-bit quantization can slightly lower exact-digit fidelity on tiny table cells compared to `2×T4` `float16`.
