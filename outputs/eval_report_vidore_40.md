# Sandarbh ViDoRe TAT-DQA (40 Distinct Pages)

> **Note — Retrieval-only evaluation** (`backend=hf`, 40 distinct real Patram 1.5 parsed pages; QA generation columns are intentionally `—`).

| Variant | R@1 | R@3 | R@5 | MRR | NDCG@5 | Token F1 | Key-Fact | Cit Acc | Conflict | Abstain | JSON OK | Lat (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_patram_dense` | 0.700 | 0.850 | 0.850 | 0.775 | 0.795 | — | — | — | — | — | — | 0.225 |
| `ablation_bm25_only` | 0.875 | 0.925 | 0.925 | 0.900 | 0.906 | — | — | — | — | — | — | 0.001 |
| `b2_hybrid_text` | 0.675 | 0.875 | 0.875 | 0.771 | 0.798 | — | — | — | — | — | — | 0.231 |
| `b3_sandarbh` | 0.675 | 0.875 | 0.875 | 0.771 | 0.798 | — | — | — | — | — | — | 0.232 |
| `b4_sandarbh_rerank` | 0.800 | 0.875 | 0.875 | 0.838 | 0.847 | — | — | — | — | — | — | 8.531 |
