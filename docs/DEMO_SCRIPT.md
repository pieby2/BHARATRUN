# Sandarbh v8 — recording script (2 minutes 50 seconds)

## Before pressing Record

1. Open PowerShell in the inner project folder:
   `C:\Users\prakh\Downloads\BHARATRUN-main\BHARATRUN-main`
2. Start the dashboard with `python -m streamlit run app.py` and open `http://localhost:8501`.
3. In Settings, select Inference backend = **cache**. Keep Offline dense fallback ON. Leave Retrieval-only mode, Tender version checks (B7), Verified table lookup (B6), Adaptive retrieval (B5), and Compare with BGE reranker (B4) OFF. Leave the cutoff blank. Do not upload documents. This reproduces the saved B1 vs B3 query.
4. Make the browser full screen. Start at the top of the Clause-diff query tab. If needed, zoom out one step to fit both panels while keeping the text readable.
5. In the scenario selector, choose **What EMD is required for the 5 HP AC Submersible solar pump lot?** Confirm the question appears in the text field. Do not click Compare yet.
6. Keep this script on your phone or a separate window. Speak naturally at roughly 110–125 words/minute. Perform the actions in the left column while speaking the words on the right. Pause briefly when a result loads. Aim for 2:50 and stop before 3:00.

## Exact words and actions

| Video time | What to open / click / point at | Read aloud |
|---|---|---|
| 0:00–0:18 | Show the main title and caption. Point to the page and document counts. | "Hello, I'm Prakhar Chaubey. This is Sandarbh, built for BharatGen's Read, then Retrieve track. It helps Indian tender bidders find revised conditions and check the documents behind each answer." |
| 0:18–0:43 | Show the selected EMD question. Click **Compare Naive RAG vs. Sandarbh** once. Let the panels load. Point to the left abstention and the right amendment alert. | "Here is a synthetic solar-pump tender. I am asking for the earnest money deposit for the five-horsepower lot. The baseline abstains because its quote check fails. Sandarbh finds the corrigendum and compares the two values." |
| 0:43–1:03 | Point to the crossed-out Rs 45,000 and revised Rs 38,000 on the right. Scroll to **Source quotes**, expand it, and point to the green Verified quote for CORRIGENDUM. | "The original deposit was forty-five thousand rupees. The revised amount is thirty-eight thousand. We can inspect the quoted evidence and distinguish verified from unverified citations. This query replays recorded Patram output, with quote verification performed locally." |
| 1:03–1:33 | Click **Tender evidence**. In **Tender or amendment reference**, select **RFP-GP-2026/88**. Point to **bid deadline** and **EMD for 5 HP** in the impact table. In **Compare source pages**, select **bid deadline**. Scroll to the two document images and quotes. If desired, click **Download amendment report**. | "Now I open the amendment report. The submission deadline changes from July fifth to July twentieth, at five PM. Sandarbh displays both source pages and the amended deposit. A condition whose revision cannot be confirmed is flagged for review. The bidder can export the report and check the original notice." |
| 1:33–1:57 | Click **Format × chunker lab**. Point to the format/chunker table. Scroll to **Inspect same page across Patram 1.5 formats**, and click the **markdown** or **json_structured** tab. | "Patram one point five, seven billion parameters, reads page images into structured text and reference metadata. Sandarbh preserves tables, combines keyword and semantic retrieval, follows amendment links, and checks citations. This is how we turn page images into usable evidence." |
| 1:57–2:22 | Click **Benchmark reports**. Point to the 200-question summary and the B6 row in the table. Scroll briefly to the external retrieval columns. | "For evaluation, we ran live Patram inference on two T4 GPUs. Our two-hundred-question challenge included forty Hindi queries. B6 detected all forty expected conflicts, abstained on all twenty traps, and correctly matched the expected response type in one hundred sixty-seven cases. We also evaluated retrieval on one hundred external ViDoRe pages." |
| 2:22–2:42 | Click **Failure analysis**. Set **Observed decision** to **CONFLICT**. Point to the count of 28. Scroll to the **Which ranking found the page?** table, then the **Deadline checks on supplied text** table. | "There were twenty-eight false conflict alerts. BM25 led external first-page retrieval, and the new fusion experiment did not beat it. Our offline version rules handled one hundred forty familiar challenge questions correctly, and twelve separate supplied-text checks passed." |
| 2:42–2:54 | Return to the Tender evidence tab and hold on the two source pages. | "The full follow-up GPU run is unfinished. The saved results and local audit are reproducible. Our next step is independent public-scan testing. Thank you." |

## If something unexpected happens

- If the recorded query warning appears, check that the backend is **cache**, the scenario is unchanged, and the advanced toggles and cutoff are off. The archive includes the exact original page images. Never claim a new model run if the app says it is using recorded answers.
- If the dashboard reloads, repeat the Tender evidence selections, then continue with the failure analysis.
- If you are close to 3 minutes, skip the Format lab actions and continue directly to Benchmark reports.
- Do not show HF tokens or other credentials on camera. The demo runs locally with archived Patram responses. The v5 live GPU benchmark is complete; v8 changes are CPU-verified. Avoid saying all 200 questions passed. The 140/200 figure refers only to questions handled by the offline rules.
