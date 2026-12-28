# Sandarbh v5 — Kaggle evaluation evidence

All three requested live-run reports exist in the recovered archive. The external run is retrieval-only. The original and challenge runs include answer generation. No mock or offline replay scores are used in the tables below.

## Provenance

- Archive: `sandarbh_v5_results.zip`
- SHA-256: `203ba7e15dc8e4f766c90a715a94b524263dad20a44c75fecb4c0af0a0da573c`
- ZIP integrity check passed.
- GPU: 2 × Tesla T4, 29.1 GB total, FP16 sharded (`device_map=auto`), auto quantization selected no quantization.
- Model: `bharatgenai/Patram1.5-7B`; dense encoder: `BAAI/bge-m3`.
- Software in archive: torch 2.11.0+cu130, transformers 4.57.3, sentence-transformers 5.7.0.
- No claim is made that every generation call was cold: response caching is shared across variants.

## Original — 10 pages, 20 questions

| Variant | Recall@1 | Recall@3 | Key-fact recall | Quote + gold page | Conflict recall | Trap abstention | Exact status match | Flag events | Distinct flagged IDs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 digital text | 64.58% | 75.00% | 44.79% | 78.57% | 60.00% | 100.00% | 12/20 | 14 | 9 |
| B1 dense | 64.58% | 97.92% | 56.25% | 50.00% | 40.00% | 100.00% | 13/20 | 7 | 7 |
| BM25 | 77.08% | 100.00% | 68.75% | 66.67% | 20.00% | 100.00% | 15/20 | 5 | 5 |
| B3 Sandarbh | 45.83% | 100.00% | 91.67% | 78.26% | 100.00% | 100.00% | 19/20 | 1 | 1 |
| B5 adaptive | 58.33% | 100.00% | 90.62% | 86.96% | 100.00% | 100.00% | 19/20 | 1 | 1 |
| B6 verified | 58.33% | 100.00% | 82.29% | 91.30% | 60.00% | 100.00% | 18/20 | 2 | 2 |

## Challenge — 40 pages, 200 questions

| Variant | Recall@1 | Recall@3 | Key-fact recall | Quote + gold page | Conflict recall | Trap abstention | Exact status match | Flag events | Distinct flagged IDs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 dense | 48.06% | 63.06% | 52.50% | 39.82% | 37.50% | 100.00% | 89/200 | 192 | 126 |
| BM25 | 88.89% | 100.00% | 68.06% | 42.50% | 92.50% | 100.00% | 86/200 | 114 | 114 |
| B3 Sandarbh | 88.89% | 100.00% | 62.78% | 73.77% | 97.50% | 100.00% | 159/200 | 41 | 41 |
| B5 adaptive | 88.89% | 100.00% | 65.00% | 76.79% | 67.50% | 100.00% | 149/200 | 51 | 51 |
| B6 verified | 88.89% | 100.00% | 65.83% | 81.07% | 100.00% | 100.00% | 167/200 | 33 | 33 |

## External ViDoRe TAT-DQA — 100 distinct pages, 100 questions

Retrieval only; no external answer correctness, quote accuracy, or abstention claim.

| Variant | Recall@1 | Recall@3 | Recall@5 | MRR | Retrieval misses |
| --- | --- | --- | --- | --- | --- |
| B1 dense | 57.00% | 76.00% | 81.00% | 0.6675 | 19 |
| BM25 | 69.00% | 84.00% | 86.00% | 0.7600 | 14 |
| B3 Sandarbh | 50.00% | 84.00% | 86.00% | 0.6667 | 14 |
| B5 adaptive | 51.00% | 84.00% | 86.00% | 0.6717 | 14 |
| B6 verified | 51.00% | 84.00% | 86.00% | 0.6717 | 14 |

## Findings and limitations

- Challenge B6: 167/200 exact status matches (83.5%), 40/40 expected conflicts identified, 20/20 traps abstained, and 33 flagged queries. B5: 149/200, 27/40, 20/20 and 51 flagged queries. The flag reduction is 35.29%. A status match does not establish complete answer correctness.
- B6 improves the challenge quote-plus-gold-page rate from 76.79% to 81.07%. It achieves 65.83% key-fact recall; BM25 reaches 68.06% on the same suite.
- In the original 20-question run, B6 fixes q09 using an exact parsed table row: 40 units, Rs 1,65,000 per unit, verified in the retrieved context. B6 has 91.30% quote-plus-gold-page rate versus B5 at 86.96%. However, q13 and q16 are now abstentions because citations could not all be verified after one retry; conflict recall falls from 5/5 to 3/5. Keep these failures visible.
- B6 reports 0/20 correct statuses for the challenge date category (original-deadline questions); overly broad conflict handling is a priority for future work. Of 140 expected ANSWERED cases, 107 are ANSWERED, 28 are CONFLICT, and 5 are ABSTAIN. No deterministic table lookup was used on the 200-query challenge; improvements there cannot be attributed to that lookup alone.
- External retrieval: B6 and BM25 tie at Recall@3 84%; BM25 is stronger at Recall@1 (69% vs 51%). The synthetic challenge is templated and cannot demonstrate broad real-world generalization.
- B6 challenge records 200 cache hits and 46 fresh generation calls, compared with B5 8 cache hits and 192 fresh calls. The reported 8.6444 vs 16.9723 s average latency is cache-confounded and must not be advertised as a clean GPU speedup.
- Recorded B6 challenge per-process peak allocated memory: 10,307.9 and 10,904.8 MiB on GPUs 0 and 1. These are cumulative PyTorch allocation peaks, not total hardware memory usage.
- Quote-plus-gold-page rate measures emitted quotes that match a gold page in parsed context; this is not a guarantee of answer entailment or pixel-level correctness. Flag events can overlap on one query. Retrieval misses are defined by incomplete gold-page recall at top five.

## Evidence in the archive

- Original: `outputs/gpu_v5_auto_first/original/eval_results_synthetic.json`
- Challenge: `outputs/gpu_v5_auto_first/challenge/eval_results_synthetic.json`
- ViDoRe: `outputs/gpu_v5_auto_first/vidore/runs_tmp/retrieval/eval_results_vidore.json`

- `data/challenge/ground_truth.json` contains expected categories and answers. The evaluation JSONs include per-query outputs, citation verification and failure flags. Variant checkpoints and response caches are also present.

## Submission recommendation

Use B6 as the main verified-evidence variant, describe B3/B5 and BM25 as comparison methods, disclose the original-suite regression and external first-rank limitation, and show the q09 table example. Submit the completed results before the deadline; no additional full GPU run is required to report these measurements.
