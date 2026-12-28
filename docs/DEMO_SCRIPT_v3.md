> Historical draft. Use README judge quickstart for current scores, known abstentions and replay commands.

# Sandarbh — 3-Minute Demo Video Script (v3)

Target length: **2:45 – 2:55** (strictly under the **3:00** HackerEarth cap!).

| Timestamp | Visual on Screen | Narration (Key Points) |
| :--- | :--- | :--- |
| **0:00 – 0:25** | Title slide: *"Sandarbh — Never Quote an Outdated Circular"* + skewed RFP stamp thumbnail | "In India, an MSME or compliance officer who reads only the 2025 circular or the original tender RFP loses real money when a 2026 amendment or corrigendum quietly changes the fee cap or EMD. Meet **Sandarbh**, built end-to-end on **BharatGen Patram 1.5-7B**." |
| **0:25 – 1:15** | Live Streamlit UI (`app.py`) — **Clause-Diff query tab** | Run **3 scenarios** side-by-side (`B1 Naive` vs. `Sandarbh + BGE rerank`): **(1) Cooling-off conflict** — point at the **Old → New Clause-Diff card** with strikethrough `3 calendar days → 5 business days` and side-by-side 2025 & 2026 page thumbnails! **(2) 5 HP EMD corrigendum** (`Rs 45,000 → Rs 38,000`). **(3) Unanswerable trap** (`gold loan LTV` or `Aadhaar number`) — clean **Abstained safely** badge! |
| **1:15 – 1:55** | Live Streamlit UI — **Format × Chunker Lab tab** | Show the **same page** parsed by Patram 1.5 into `plain_text`, `markdown`, `html`, and `json_structured`, then highlight the bar chart: "We ran the **Track 2 format × chunker experiment** against real **Tesseract OCR**: **`html` + `element_atomic`** won every sub-page chunker — **MRR 0.896**, beating Markdown (`0.823`) and Tesseract (`0.745`)!" |
| **1:55 – 2:35** | **Benchmark Reports tab** (`v3` Synthetic + `40` DISTINCT ViDoRe pages) | Show **`b4_sandarbh_rerank`** hitting **`MRR 1.000`, `NDCG@5 1.000`, `Citation Acc 1.000`, `Conflict 1.000`, `Abstain 1.000`, `JSON OK 1.000`, `0 failures`** (vs. `9` on `b0`). Then show the **non-ceilinged 40-page `vidore/tatdqa_test` benchmark** (random `R@3 = 7.5%`): honest takeaway — reranker lifts hybrid `MRR` `+0.067`, BM25 wins exact-entity finance lookups (`0.900`), and 3/5 misses are deictic queries like *'What does the table show?'*." |
| **2:35 – 2:55** | GitHub README + Kaggle `2×T4` note | "Runs free on **Kaggle `2×T4`** in full `float16`, zero real PII, and ships with **222 cached live Patram 1.5 responses** so judges can reproduce everything in seconds. Thank you!" |
