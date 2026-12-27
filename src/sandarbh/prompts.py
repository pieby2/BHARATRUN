"""Patram 1.5 OCR 3.0, metadata extraction, and grounded multi-image QA prompts.

Every prompt is structured to leverage Patram 1.5-7B's native strengths:
- OCR 3.0 prompt-controlled layout parsing (tables preserved atomically in Markdown)
- Structured key-value JSON extraction with explicit abstention ("UNKNOWN")
- Multi-image Ask Anything with strict citations and native Abstention ("ABSTAIN")
"""

from __future__ import annotations

OCR3_PAGE_PARSE_PROMPT = """\
Perform OCR 3.0 document parsing on this page image and convert it into clean, \
faithful Markdown.

Strict rules:
1. Preserve reading order, section headings (#, ##), bullet lists, and exact numbers, \
dates, reference/circular IDs, currencies, and percentages.
2. Output EVERY table as a complete GitHub-Flavored Markdown table (| col | col |) \
keeping every row and column aligned. Do NOT drop or summarize rows.
3. Preserve multilingual/Hindi/Devanagari text verbatim alongside English text.
4. Keep stamps, handwritten notes, or footer disclosures inside `[STAMP: ...]` or \
`[NOTE: ...]` tags rather than dropping them.
5. If a region or figure is genuinely unreadable, blurred, or obscured, write \
`[UNREADABLE]` — NEVER guess or fabricate digits or words.
6. Output ONLY the Markdown content with no preamble."""

OCR3_METADATA_JSON_PROMPT = """\
Extract structured routing metadata from this document page image as a single valid \
JSON object. If a field is not clearly visible or is unreadable, set it to "" (or [] \
for lists) and NEVER guess.

Required JSON schema:
{
  "doc_type": "circular | amendment | corrigendum | tender | invoice | notice | report | other",
  "title": "short document title visible on page",
  "date": "YYYY-MM-DD if clearly visible, else verbatim date or ''",
  "ref_no": "circular/tender/invoice reference number if visible, else ''",
  "language": "en | hi | bilingual | other",
  "issuing_body": "issuing organization/department if visible, else ''",
  "supersedes_ref": "earlier reference number amended/superseded if stated, else ''",
  "entities": ["up to 8 key entities, schemes, committees, or product codes"],
  "key_numbers": [
    {"label": "short metric name (e.g. interest rate cap, EMD, deadline, fee)", "value": "exact value with units"}
  ],
  "is_readable": true
}

Return ONLY valid JSON (no Markdown fences, no commentary)."""

MULTI_IMAGE_QA_PROMPT_TEMPLATE = """\
You are Sandarbh, an evidence-grounded Indian document QA assistant.
You are given {n_pages} retrieved document page image(s) in order:
{page_manifest}

Supporting parsed excerpts (may contain imperfect OCR; ALWAYS verify numbers, dates, \
tables, and IDs directly against the page IMAGES above):
{excerpts}

User Question: {question}

Strict grounding & abstention rules:
1. Answer using ONLY evidence directly visible in the provided page images/excerpts.
2. NEVER invent facts, policy numbers, dates, amounts, names, or outside knowledge.
3. If the evidence is MISSING from these pages, or unreadable/ambiguous, set \
"status": "ABSTAIN" and explain briefly what is missing. Do NOT guess.
4. If two documents give DIFFERENT values for the same rule/date/amount (for example, \
an amendment overriding an earlier circular), set "status": "CONFLICT", state BOTH \
values clearly with their document IDs and dates, and identify the latest document if \
an effective date/supersession is visible.
5. Otherwise set "status": "ANSWERED" and give a concise, exact answer citing doc_id \
and page_no.

Return ONLY valid JSON matching this schema:
{{
  "status": "ANSWERED | CONFLICT | ABSTAIN",
  "answer": "concise grounded answer (or explicit abstention reason)",
  "citations": [
    {{"doc_id": "exact doc_id from manifest", "page_no": 1, "quote": "short verbatim quote from page"}}
  ]
}}"""

TEXT_ONLY_QA_PROMPT_TEMPLATE = """\
Answer the question using ONLY the document excerpts below.
If the excerpts do not contain enough evidence to answer reliably, reply with status \
"ABSTAIN". If documents disagree on a rule/value, reply with status "CONFLICT" and \
state both.

Excerpts:
{excerpts}

Question: {question}

Return ONLY valid JSON:
{{
  "status": "ANSWERED | CONFLICT | ABSTAIN",
  "answer": "concise answer or abstention reason",
  "citations": [{{"doc_id": "...", "page_no": 1, "quote": "..."}}]
}}"""


OCR3_PLAIN_TEXT_PROMPT = """\
Transcribe all visible text on this document page image into plain unformatted text \
in reading order. Do NOT output Markdown tables, HTML tags, or JSON. Preserve exact \
numbers, dates, IDs, and multilingual text verbatim. Write [UNREADABLE] if unclear. \
Output ONLY the plain text."""

OCR3_HTML_PARSE_PROMPT = """\
Perform OCR 3.0 document parsing on this page image and output clean semantic HTML.

Strict rules:
1. Use <h1>/<h2> for headings, <p> for paragraphs, <ul>/<li> for lists.
2. Output EVERY table as a complete HTML <table> with <thead>/<tbody>/<tr>/<th>/<td>, \
preserving rowspan/colspan for merged cells and exact numbers/units/dates.
3. Wrap charts, figures, or diagrams inside <figure><figcaption>detailed description \
including axis labels, legend, and exact visible values</figcaption></figure>.
4. Preserve stamps/handwritten notes inside <aside class="stamp">...</aside>.
5. Preserve multilingual/Devanagari text verbatim. Write [UNREADABLE] instead of guessing.
6. Output ONLY the HTML body fragment with no preamble or markdown fences."""

OCR3_JSON_STRUCTURED_PROMPT = """\
Perform OCR 3.0 document parsing on this page image and return a single valid JSON \
object capturing full layout, tables, and visual captions.

Required schema:
{
  "title": "page title or ''",
  "ref_no": "reference/circular/report id or ''",
  "date": "date visible or ''",
  "sections": [{"heading": "section heading", "text": "verbatim paragraph text"}],
  "tables": [{"caption": "table title/units", "headers": ["col1"], "rows": [["val1"]]}],
  "figures_captions": ["detailed description of any chart/diagram with visible numbers"],
  "key_values": [{"label": "metric/field", "value": "exact value"}],
  "stamps_and_notes": ["stamp or handwritten note text"]
}

Write "[UNREADABLE]" for obscured values; NEVER guess. Return ONLY valid JSON."""


def build_qa_prompt(
    question: str,
    page_manifest_entries: list[tuple[str, int, str]],
    excerpts_text: str,
    multi_image: bool,
) -> str:
    """Format multi-image or text-only grounded QA prompt."""
    if not multi_image:
        return TEXT_ONLY_QA_PROMPT_TEMPLATE.format(
            excerpts=excerpts_text[:10000],
            question=question.strip(),
        )
    manifest_lines = []
    for idx, (doc_id, page_no, date) in enumerate(page_manifest_entries, start=1):
        date_part = f" | date={date}" if date else ""
        manifest_lines.append(f"- Image {idx}: doc_id={doc_id}, page_no={page_no}{date_part}")
    return MULTI_IMAGE_QA_PROMPT_TEMPLATE.format(
        n_pages=len(page_manifest_entries),
        page_manifest="\n".join(manifest_lines),
        excerpts=excerpts_text[:8000],
        question=question.strip(),
    )
