# Sandarbh IR Ablation (Synthetic)

> **Note — Retrieval-only evaluation** (`backend=hf`, real Patram 1.5 parsed pages; QA generation columns are intentionally `—`).

| Variant | Recall@3 | Recall@5 | MRR | Token F1 | Key-Fact Rec | Cit Acc | Conflict Rec | Trap Abstain | Avg Lat (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_naive_text` | 0.750 | 0.750 | 0.875 | — | — | — | — | — | 0.262 |
| `b1_patram_dense` | 0.979 | 0.979 | 0.927 | — | — | — | — | — | 0.258 |
| `ablation_bm25_only` | 1.000 | 1.000 | 1.000 | — | — | — | — | — | 0.000 |
| `b2_hybrid_text` | 1.000 | 1.000 | 0.865 | — | — | — | — | — | 0.267 |
| `b3_sandarbh` | 1.000 | 1.000 | 0.865 | — | — | — | — | — | 0.266 |
