# HackerEarth submission checklist

**Project name:** Sandarbh – Evidence-Grounded Tender Amendment Retrieval

**Track:** Track 2, Read, then retrieve

**Repository:** https://github.com/pieby2/BHARATRUN

**Project description (paste in the form):**

Sandarbh helps Indian tender bidders and procurement teams identify changed conditions in original notices and corrigenda. BharatGen Patram 1.5-7B reads page images into structured text and metadata. Sandarbh preserves tables, retrieves relevant pages using BM25 and BGE-M3, follows amendment references, verifies source quotations and flags uncertain conditions for manual review. Live v5 dual-T4 evaluation includes 20 original questions, a 200-question synthetic QA challenge and 100 external ViDoRe retrieval queries. B6 matched 167/200 challenge response types, caught 40/40 expected conflict cases and abstained on 20/20 traps, while also generating 28 false alerts. The v8 release adds source comparison, a reproducible CPU audit, and a failure dashboard. Offline B7 rules matched all 140 challenge cases they handled; the independent public-scan and full v8 GPU evaluations remain future work.

**Submit these files/links:**

- Public repository URL above.
- Two-page write-up: [Sandarbh_v8.pdf](Sandarbh_v8.pdf).
- Evaluation evidence: [live v5 reports](../evidence/v5_live_reports.zip), [detailed analysis](V5_EVALUATION_RESULTS.md), [reproducible CPU audit](../evaluate.py).
- Record a video up to 3 minutes. Follow [the exact timed demo script](DEMO_SCRIPT.md) and upload the recording or paste its shareable URL as the event form requires.

**Before submitting:**

- Confirm video plays with readable text and no private access tokens.
- Check the repository and report links open while signed out.
- State that original GPU results are v5 and the v8 experiments were CPU-only.
- Submit through the [official event site](https://bharatgen.hackerearth.com/) and retain confirmation. Check the event page's final submission time and form fields.

No fresh GPU run is necessary to reproduce the saved evidence.
