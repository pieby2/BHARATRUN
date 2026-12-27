# Sandarbh ViDoRe TAT-DQA Report

> **Note — 4-page pilot (retrieval-only, real Patram 1.5 parses).** Superseded by the non-ceilinged 40-distinct-page run in `eval_report_vidore_40.md`.

| Variant | Recall@3 | Recall@5 | MRR | Token F1 | Key-Fact Rec | Cit Acc | Conflict Rec | Trap Abstain | Avg Lat (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_patram_dense` | 1.000 | 1.000 | 0.850 | — | — | — | — | — | 0.230 |
| `ablation_bm25_only` | 0.950 | 0.950 | 0.917 | — | — | — | — | — | 0.000 |
| `b2_hybrid_text` | 1.000 | 1.000 | 0.817 | — | — | — | — | — | 0.230 |
| `b3_sandarbh` | 1.000 | 1.000 | 0.817 | — | — | — | — | — | 0.227 |
