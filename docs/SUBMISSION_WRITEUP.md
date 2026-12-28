# Sandarbh | Track 2 — Read, then retrieve

A procurement officer asks for a bid deadline. The original notice gives one date and a later corrigendum gives another. Sandarbh brings both pages into view, so the officer can check what changed before acting.

Patram 1.5-7B reads document images into Markdown and metadata. Sandarbh keeps tables together, combines keyword and multilingual semantic search, and follows amendment references. B6 can answer a constrained quantity and price lookup from a unique table row. For generated answers it checks quotes against retrieved pages and allows one retry when verification fails.

## Sandarbh v5 | What changed when a tender was amended?

On **200 synthetic questions across 40 pages**, Sandarbh B6 flagged **40 of 40 expected conflicts** and abstained on **20 of 20 unanswerable questions**. It also raised 28 false conflict alerts. Across all 200 questions, it chose the expected response type 167 times (83.5%). This measures the decision to answer, flag a conflict or abstain. Answer content is scored separately.

We ran **Patram 1.5-7B in FP16 across two Tesla T4 GPUs on Kaggle**. The full QA challenge included 40 Hindi questions over English documents. Variants shared cached model responses, so their elapsed times cannot establish a speed advantage.

### Evidence quality and retrieval

| Pipeline | Challenge Recall@3 | Key-fact recall | Quotes matched on correct page | External Recall@1 | External Recall@3 |
|---|---:|---:|---:|---:|---:|
| Dense (BGE-M3) | 63.06% | 52.50% | 39.82% | 57.00% | 76.00% |
| BM25 | 100.00% | 68.06% | 42.50% | 69.00% | 84.00% |
| B3 hybrid | 100.00% | 62.78% | 73.77% | 50.00% | 84.00% |
| B5 adaptive | 100.00% | 65.00% | 76.79% | 51.00% | 84.00% |
| B6 verified | 100.00% | 65.83% | 81.07% | 51.00% | 84.00% |

B6 matched more of its quoted evidence to the correct source page than either baseline. BM25 recovered more key facts. On **100 distinct ViDoRe TAT-DQA pages**, B6 and BM25 both found the relevant page in the top three for 84 of 100 queries. BM25 ranked it first more often. This external test measured retrieval only.

### A verified table answer

In the separate 20-question suite, Q09 asks for the quantity and unit ceiling cost for a 3 HP DC Surface pump. B6 selected the unique matching row on page 1 of RFP-GP-2026/88 and checked the entire row against Patram's parsed text.

**3 HP DC Surface: unit ceiling cost Rs 1,65,000, quantity 40.**

`| 3 HP DC Surface | 40 | Rs 1,65,000 | Rs 28,000 | 5 years comprehensive |`

A matching quote confirms that the text appears on the cited page. It cannot establish that every claim is correct. B6 abstained on two original conflict questions (Q13 and Q16) after a citation failed verification, detecting 3 of 5 conflicts in that suite. The direct table lookup fired once in the original suite and never in the 200-question challenge.

## What the failures teach us

B6 reduced flagged challenge questions from 51 to 33 versus B5. Among the 33, it flagged 28 ordinary questions as conflicts and abstained on five. All 20 questions asking for an original deadline received the wrong response type. 

The challenge uses repeated synthetic templates. For the external retrieval test, BM25 remains a strong baseline. The pipeline comparisons change multiple components, so these results cannot isolate the effect of a single feature.

## B7 follow-up | Offline regression test

The v5 Kaggle run caught all 40 expected conflicts but also flagged 28 ordinary questions. Its alert precision was **58.82%**. Only 14 of 40 comparison outputs included the expected document pair in their structured findings. Just three answer texts contained both expected values.

B7 checks explicit amendment references, separates original and revised requests, and quotes complete source lines or rows. On the same synthetic development set, these rules covered **140/200** questions, including the 20 original deadlines and 40 comparisons. All 140 matched the expected status and required fact strings. All 40 comparisons included both expected values, the correct document pair and matching citations on both pages. We checked both frozen candidate lists and fresh local retrieval over the same Patram parses. These rules were developed after reviewing failures on this set. The other 60 questions and a fresh end-to-end GPU evaluation remain outside this result. Unseen layouts, ambiguous revisions and OCR errors require independent testing.

## Reproduction

Run `python evaluate.py --mode reproduce` from the repository root for the CPU audit.

Open the [v5 notebook](../notebooks/Sandarbh_Kaggle_v5.ipynb) in Kaggle with two T4 GPUs, Internet and authorized Patram access through the HF_TOKEN secret. Enable LIVE, FULL_STRESS_QA and EXTERNAL. Use a fresh run tag. The [evaluation report](V5_EVALUATION_RESULTS.md) identifies the source archive, per-query audit files, environment and cache usage. The [earlier format and chunking experiment](../outputs/format_chunk_matrix.md) is separate from v5.
