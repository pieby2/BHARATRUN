"""Generate a 100% PII-free synthetic Indian multi-document corpus + ground truth QA.

Why synthetic?
- Zero risk of violating HackerEarth's strict ban on real Aadhaar/PAN/bank/medical records.
- 100% reproducible, CC0/MIT-safe, and ships right inside the repo.
- Models real Indian document pain points:
  * Dense fee/EMD tables
  * Reference IDs & cross-document amendments/corrigenda (stale vs. latest conflicts!)
  * Bilingual English + Hindi labels (uses system Indic font when present, else clean romanized note)
  * Phone-scan degradation (skew, blur, faded contrast, rubber stamp)
  * Unanswerable trap questions to rigorously test Patram 1.5 Abstention!

Usage:
    python scripts/build_synthetic_corpus.py --out_dir data/synthetic_corpus
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sandarbh.pdf_utils import apply_scan_degradation  # noqa: E402

PAGE_W, PAGE_H = 1240, 1754  # A4 aspect ratio (~150 DPI)


def _load_font(size: int, bold: bool = False, indic: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    if indic:
        candidates += [
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
            "C:/Windows/Fonts/Nirmala.ttc",
            "C:/Windows/Fonts/mangal.ttf",
        ]
    if bold:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
        ]
    else:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _has_indic_font() -> bool:
    """True only when an Indic font exists AND Pillow has libraqm (HarfBuzz) shaping."""
    try:
        from PIL import features  # type: ignore

        if not features.check("raqm"):
            return False
    except Exception:
        return False
    for path in [
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
        "C:/Windows/Fonts/Nirmala.ttc",
        "C:/Windows/Fonts/mangal.ttf",
    ]:
        if Path(path).exists():
            return True
    return False


def _new_canvas(banner_left: str, banner_right: str) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), (253, 252, 249))
    draw = ImageDraw.Draw(img)
    f_hdr = _load_font(20, bold=True)
    f_wm = _load_font(16)
    # Top header bar
    draw.rectangle((60, 50, PAGE_W - 60, 108), fill=(22, 48, 82))
    draw.text((80, 68), banner_left, fill=(255, 255, 255), font=f_hdr)
    draw.text((PAGE_W - 430, 70), banner_right, fill=(226, 232, 240), font=f_wm)
    # Subtle watermark footer
    draw.line((60, PAGE_H - 95, PAGE_W - 60, PAGE_H - 95), fill=(190, 198, 210), width=2)
    draw.text(
        (80, PAGE_H - 78),
        "SYNTHETIC PUBLIC DEMO DOCUMENT — CREATED FOR PATRAM INNOVISION HACKATHON (ZERO REAL PII)",
        fill=(120, 128, 140),
        font=f_wm,
    )
    return img, draw, 140


def _draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    max_width: int,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int] = (28, 33, 43),
    line_gap: int = 10,
) -> int:
    words = text.split()
    line = ""
    for word in words:
        candidate = (line + " " + word).strip()
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width or not line:
            line = candidate
        else:
            draw.text((x, y), line, fill=fill, font=font)
            y += (bbox[3] - bbox[1]) + line_gap
            line = word
    if line:
        bbox = draw.textbbox((0, 0), line, font=font)
        draw.text((x, y), line, fill=fill, font=font)
        y += (bbox[3] - bbox[1]) + line_gap
    return y


def _draw_table(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    col_widths: list[int],
    headers: list[str],
    rows: list[list[str]],
    row_h: int = 52,
) -> int:
    f_th = _load_font(20, bold=True)
    f_td = _load_font(19)
    total_w = sum(col_widths)
    # Header row
    draw.rectangle((x, y, x + total_w, y + row_h), fill=(230, 236, 245), outline=(90, 102, 120), width=2)
    cx = x
    for w, h_txt in zip(col_widths, headers):
        draw.line((cx, y, cx, y + row_h), fill=(90, 102, 120), width=2)
        draw.text((cx + 12, y + 14), h_txt, fill=(18, 32, 54), font=f_th)
        cx += w
    y += row_h
    for r_idx, row in enumerate(rows):
        bg = (255, 255, 255) if r_idx % 2 == 0 else (246, 248, 252)
        draw.rectangle((x, y, x + total_w, y + row_h), fill=bg, outline=(120, 130, 145), width=2)
        cx = x
        for w, val in zip(col_widths, row):
            draw.line((cx, y, cx, y + row_h), fill=(120, 130, 145), width=1)
            draw.text((cx + 12, y + 15), val, fill=(28, 33, 43), font=f_td)
            cx += w
        y += row_h
    return y + 20


def _page_spec() -> list[dict[str, Any]]:
    has_hi = _has_indic_font()
    hi_line = (
        "योजना सारांश: ग्राम ऊर्जा सूक्ष्म अनुदान 2026 — पात्र स्वयं सहायता समूहों को 40% पूंजीगत सहायता।"
        if has_hi
        else "Yojana Saransh (Hindi): Gram Urja Sookshma Anudan 2026 — Patra SHG ko 40% poonjigat sahayata."
    )
    hi_elig = (
        "पात्रता शर्तें: न्यूनतम 2 वर्ष का पंजीकृत कार्यकाल और पिछले 12 महीनों की ऑडिटेड बही।"
        if has_hi
        else "Patrata Shartein (Hindi): Nyoonatam 2 varsh ka panjikrit karyakal aur pichle 12 maheenon ki audited bahi."
    )
    return [
        {
            "doc_id": "SYN_DL_MASTER_2025",
            "page_no": 1,
            "banner_l": "SYNTHETIC FINANCIAL REGULATOR — MASTER DIRECTION",
            "banner_r": "Ref: SYN-DL-2025/04 | 2025-04-15",
            "title": "Digital Lending & Key Fact Statement (KFS) Norms — 2025",
            "sections": [
                ("1. Scope and Reference", "This synthetic Master Direction (Reference No. SYN-DL-2025/04, effective 2025-04-15) applies to all Regulated Digital Lenders (RDLs) and Lending Service Providers (LSPs) offering small-ticket personal or MSME credit up to Rs 5,00,000."),
                ("2. Cooling-Off Period", "Every borrower shall be provided a mandatory cooling-off / look-up period of 3 calendar days from loan disbursal during which the borrower may exit the digital loan by paying the principal and proportionate APR without any penalty."),
                ("3. Grievance Redressal SLA", "The designated Nodal Grievance Redressal Officer (GRO) must acknowledge any complaint within 48 hours and resolve it within 30 calendar days. Escalation contact: gro-support@synthetic-demo.example."),
                ("4. Data Localization", "All borrower transaction logs and consent artifacts generated under this synthetic circular must remain stored on servers physically located within India."),
            ],
            "table": None,
            "degrade": False,
            "stamp": None,
            "indic": False,
            "text_dump": "Master Direction SYN-DL-2025/04 effective 2025-04-15. Digital Lending KFS Norms. Up to Rs 5,00,000. Cooling-off period: 3 calendar days without penalty. Grievance SLA: acknowledge 48 hours, resolve within 30 calendar days. gro-support@synthetic-demo.example. Data localization within India.",
        },
        {
            "doc_id": "SYN_DL_MASTER_2025",
            "page_no": 2,
            "banner_l": "SYNTHETIC FINANCIAL REGULATOR — MASTER DIRECTION",
            "banner_r": "Ref: SYN-DL-2025/04 | Page 2",
            "title": "Annex A: Maximum Fee, Processing & Penal Charge Caps (2025)",
            "sections": [
                ("5. Standardized KFS Fee Table", "All RDLs must disclose the exact annualized charges inside the Key Fact Statement prior to execution. Hidden platform convenience fees outside this table are prohibited."),
            ],
            "table": (
                [280, 170, 210, 440],
                ["Loan Category", "Ticket Size Cap", "Max Processing Fee", "Penal Interest / Late Charge Rule"],
                [
                    ["Nano Personal Credit", "Rs 50,000", "2.5% of principal", "Flat Rs 250 or 2% p.a. (lower)"],
                    ["MSME Working Capital", "Rs 5,00,000", "2.5% of principal", "2.0% p.a. on overdue amount only"],
                    ["Agri Input Bridge", "Rs 1,50,000", "1.0% of principal", "No penal charge during harvest grace (15 days)"],
                    ["Education Fee Line", "Rs 2,00,000", "1.5% of principal", "1.0% p.a. after 10-day grace window"],
                ],
            ),
            "degrade": False,
            "stamp": None,
            "indic": False,
            "text_dump": "Annex A Fee Table SYN-DL-2025/04. Nano Personal Credit cap Rs 50,000 max processing fee 2.5%. MSME Working Capital cap Rs 5,00,000 max processing fee 2.5%. Agri Input Bridge cap Rs 1,50,000 max processing fee 1.0% harvest grace 15 days. Education Fee Line cap Rs 2,00,000 max processing fee 1.5%.",
        },
        {
            "doc_id": "SYN_DL_MASTER_2025",
            "page_no": 3,
            "banner_l": "SYNTHETIC FINANCIAL REGULATOR — MASTER DIRECTION",
            "banner_r": "Ref: SYN-DL-2025/04 | Page 3",
            "title": "6. LSP Compensation & Audit Obligations",
            "sections": [
                ("6.1 Direct-to-Lender Disbursement", "All loan repayments must flow directly into the Regulated Entity's bank account without passing through any LSP pass-through or nodal pool account."),
                ("6.2 Annual Compliance Audit", "Each RDL must submit a board-approved KFS compliance certificate signed by its Chief Compliance Officer by June 30 every financial year. Retention period for audit logs is 8 years."),
                ("6.3 Third-Party Bureau Reporting", "Credit bureau updates (both positive repayment and default events) must be transmitted within 7 calendar days of statement close."),
            ],
            "table": None,
            "degrade": False,
            "stamp": None,
            "indic": False,
            "text_dump": "LSP Compensation and Audit Obligations SYN-DL-2025/04. Repayments direct to Regulated Entity bank account. Annual compliance certificate by June 30. Audit log retention 8 years. Credit bureau updates within 7 calendar days.",
        },
        {
            "doc_id": "SYN_DL_AMEND_2026",
            "page_no": 1,
            "banner_l": "SYNTHETIC FINANCIAL REGULATOR — AMENDING CIRCULAR",
            "banner_r": "Ref: SYN-DL-2026/11 | 2026-08-10",
            "title": "Amendment to Digital Lending & KFS Norms (Supersedes SYN-DL-2025/04)",
            "sections": [
                ("1. Supersession Notice", "This circular (Reference No. SYN-DL-2026/11, effective 2026-08-10) explicitly supersedes the conflicting provisions in Master Direction SYN-DL-2025/04 dated 2025-04-15. All other unchanged clauses continue to remain valid."),
                ("2. Revised Cooling-Off Period", "To strengthen consumer protection, the mandatory cooling-off period is increased from 3 calendar days to 5 business days from loan disbursal, with zero exit penalty."),
                ("3. Revised Grievance Redressal SLA", "The Nodal Grievance Redressal Officer must now resolve complaints within 15 business days (reduced from 30 calendar days). Escalation portal remains gro-support@synthetic-demo.example."),
            ],
            "table": (
                [300, 260, 260, 280],
                ["Amended Clause", "Old Value (2025/04)", "New Value (2026/11)", "Effective Date"],
                [
                    ["Cooling-Off Period", "3 calendar days", "5 business days", "2026-08-10"],
                    ["Grievance Resolution SLA", "30 calendar days", "15 business days", "2026-08-10"],
                    ["Max Processing Fee (MSME)", "2.5% of principal", "1.5% of principal", "2026-08-10"],
                    ["Max Processing Fee (Nano)", "2.5% of principal", "1.5% of principal", "2026-08-10"],
                ],
            ),
            "degrade": False,
            "stamp": "AMENDED 2026",
            "indic": False,
            "text_dump": "Amending Circular SYN-DL-2026/11 dated 2026-08-10 explicitly supersedes SYN-DL-2025/04. Revised Cooling-Off Period: 5 business days (was 3 calendar days). Revised Grievance SLA: 15 business days (was 30 calendar days). Max Processing Fee for MSME and Nano reduced from 2.5% to 1.5% of principal.",
        },
        {
            "doc_id": "SYN_DL_AMEND_2026",
            "page_no": 2,
            "banner_l": "SYNTHETIC FINANCIAL REGULATOR — AMENDING CIRCULAR",
            "banner_r": "Ref: SYN-DL-2026/11 | Page 2",
            "title": "4. Transition Window & Vernacular KFS Mandate",
            "sections": [
                ("4.1 Vernacular Summary", "Starting 2026-10-01, every lender issuing digital loans in India must deliver the one-page Key Fact Statement in both English and the borrower's chosen scheduled regional language."),
                ("4.2 Legacy Loans", "Existing loans disbursed before 2026-08-10 remain governed by SYN-DL-2025/04 fee caps until renewal or restructuring."),
            ],
            "table": None,
            "degrade": False,
            "stamp": None,
            "indic": False,
            "text_dump": "Transition Window SYN-DL-2026/11. Starting 2026-10-01 Key Fact Statement must be delivered in English and chosen scheduled regional language. Legacy loans before 2026-08-10 remain under 2025/04 caps.",
        },
        {
            "doc_id": "SYN_SOLAR_RFP_2026",
            "page_no": 1,
            "banner_l": "SYNTHETIC DISTRICT ENERGY CELL — PROCUREMENT RFP",
            "banner_r": "Ref: RFP-GP-2026/88 | 2026-06-01",
            "title": "Solar Irrigation Pump Installation RFP (Phase III)",
            "sections": [
                ("1. Tender Summary", "Tender Reference RFP-GP-2026/88 (issued 2026-06-01) invites sealed technical and financial bids for supply, installation, and 5-year O&M of standalone solar irrigation pumps across 14 Gram Panchayats."),
                ("2. Key Deadlines & Eligibility", "Last date for bid submission: 2026-07-05 at 17:00 IST. Bidders must demonstrate average annual turnover of at least Rs 1.8 Crore over the preceding 3 financial years and valid BIS component certification."),
            ],
            "table": (
                [265, 145, 195, 205, 290],
                ["Pump Rating", "Qty (Units)", "Unit Ceiling Cost", "Bid Security (EMD)", "Warranty / O&M"],
                [
                    ["3 HP DC Surface", "40", "Rs 1,65,000", "Rs 28,000", "5 years comprehensive"],
                    ["5 HP AC Submersible", "65", "Rs 2,48,000", "Rs 45,000", "5 years comprehensive"],
                    ["7.5 HP AC Submersible", "25", "Rs 3,35,000", "Rs 60,000", "5 yrs + annual wash"],
                ],
            ),
            "degrade": True,
            "stamp": "RECEIVED COPY",
            "indic": False,
            "text_dump": "RFP-GP-2026/88 issued 2026-06-01 Solar Irrigation Pump Installation 14 Gram Panchayats. Submission deadline 2026-07-05 17:00 IST. Turnover Rs 1.8 Crore. 3 HP: 40 units Rs 1,65,000 EMD Rs 28,000. 5 HP: 65 units Rs 2,48,000 EMD Rs 45,000. 7.5 HP: 25 units Rs 3,35,000 EMD Rs 60,000.",
        },
        {
            "doc_id": "SYN_SOLAR_RFP_2026",
            "page_no": 2,
            "banner_l": "SYNTHETIC DISTRICT ENERGY CELL — PROCUREMENT RFP",
            "banner_r": "Ref: RFP-GP-2026/88 | Page 2",
            "title": "3. Payment Milestones & Performance Guarantee",
            "sections": [
                ("3.1 Milestone Schedule", "60% upon verified material delivery at Gram Panchayat yard, 30% upon joint commissioning certificate, and 10% retained until completion of Year-1 uptime verification (>= 95% availability)."),
                ("3.2 Performance Bank Guarantee", "Successful bidders must furnish a Performance Bank Guarantee (PBG) equal to 5% of total contract value valid for 62 months from commissioning."),
            ],
            "table": None,
            "degrade": False,
            "stamp": None,
            "indic": False,
            "text_dump": "RFP-GP-2026/88 Milestones: 60% material delivery, 30% commissioning, 10% Year-1 uptime >=95%. Performance Bank Guarantee (PBG) 5% valid 62 months.",
        },
        {
            "doc_id": "SYN_SOLAR_CORR_2026",
            "page_no": 1,
            "banner_l": "SYNTHETIC DISTRICT ENERGY CELL — CORRIGENDUM I",
            "banner_r": "Ref: CORR-GP-2026/91 | 2026-06-22",
            "title": "Corrigendum I to Tender RFP-GP-2026/88",
            "sections": [
                ("1. Amendments Issued", "This Corrigendum I (Reference No. CORR-GP-2026/91, dated 2026-06-22) modifies RFP-GP-2026/88 dated 2026-06-01 following the pre-bid conference held with MSME solar vendors."),
                ("2. Bid Submission Deadline Extended", "Original deadline 2026-07-05 at 17:00 IST is extended to 2026-07-20 at 17:00 IST."),
                ("3. Revised EMD for 5 HP Category", "To widen MSME participation, EMD for the 5 HP AC Submersible lot is reduced from Rs 45,000 to Rs 38,000. EMD values for 3 HP (Rs 28,000) and 7.5 HP (Rs 60,000) remain unchanged."),
            ],
            "table": (
                [320, 250, 250, 280],
                ["RFP-GP-2026/88 Field", "Original Value", "Revised Value", "Authority Ref"],
                [
                    ["Bid Submission Deadline", "2026-07-05 17:00 IST", "2026-07-20 17:00 IST", "CORR-GP-2026/91"],
                    ["5 HP AC Submersible EMD", "Rs 45,000", "Rs 38,000", "CORR-GP-2026/91"],
                    ["Minimum Avg Annual Turnover", "Rs 1.8 Crore", "Rs 1.2 Crore", "CORR-GP-2026/91"],
                ],
            ),
            "degrade": False,
            "stamp": "CORRIGENDUM",
            "indic": False,
            "text_dump": "Corrigendum CORR-GP-2026/91 dated 2026-06-22 modifies RFP-GP-2026/88. Bid submission deadline extended to 2026-07-20 17:00 IST. 5 HP EMD reduced from Rs 45,000 to Rs 38,000. Minimum average annual turnover reduced from Rs 1.8 Crore to Rs 1.2 Crore.",
        },
        {
            "doc_id": "SYN_BILINGUAL_NOTICE_2026",
            "page_no": 1,
            "banner_l": "SYNTHETIC RURAL LIVELIHOOD NOTICE / BILINGUAL",
            "banner_r": "Ref: NOT-SHG-2026/19 | 2026-09-05",
            "title": "Gram Urja Micro-Grant Window 2026 (SHG Subsidy Notice)",
            "sections": [
                ("1. Hindi Summary", hi_line),
                ("2. English Summary", "Registered Women Self-Help Groups (SHGs) establishing cold-storage or solar-drying micro-units are eligible for a 40% capital subsidy capped at Rs 3,20,000 per unit under reference NOT-SHG-2026/19."),
                ("3. Eligibility / Patrata", hi_elig),
            ],
            "table": None,
            "degrade": True,
            "stamp": "VERIFIED DEMO",
            "indic": True,
            "text_dump": f"NOT-SHG-2026/19 dated 2026-09-05. Gram Urja Micro-Grant 2026. {hi_line} Registered Women SHGs 40% capital subsidy capped at Rs 3,20,000 per unit. {hi_elig}",
        },
        {
            "doc_id": "SYN_BILINGUAL_NOTICE_2026",
            "page_no": 2,
            "banner_l": "SYNTHETIC RURAL LIVELIHOOD NOTICE / BILINGUAL",
            "banner_r": "Ref: NOT-SHG-2026/19 | Page 2",
            "title": "4. Required Application Packet & Helpline",
            "sections": [
                ("4.1 Documents Required", "Submit (a) SHG registration certificate (minimum 2 years old), (b) last 12 months audited ledger summary, (c) proforma vendor quotation, and (d) Gram Sabha resolution."),
                ("4.2 Application Window", "Applications open from 2026-09-15 to 2026-11-30. Block desk helpline operates Monday-Friday 10:00-16:00 IST (synthetic toll-free: 1800-000-2026)."),
            ],
            "table": None,
            "degrade": False,
            "stamp": None,
            "indic": False,
            "text_dump": "NOT-SHG-2026/19 Page 2. Documents required: SHG registration (min 2 yrs), 12 months audited ledger, vendor quotation, Gram Sabha resolution. Applications 2026-09-15 to 2026-11-30. Toll-free 1800-000-2026.",
        },
    ]


def build_ground_truth() -> list[dict[str, Any]]:
    """20 labeled queries across 5 difficulty categories (all PII-free)."""
    return [
        # Single-doc lookup (exact IDs & rules)
        {
            "id": "q01",
            "category": "single_doc_lookup",
            "query": "What is the data localization rule specified in circular SYN-DL-2025/04?",
            "gold_pages": ["SYN_DL_MASTER_2025#p001"],
            "expected_answer": "All borrower transaction logs and consent artifacts must remain stored on servers physically located within India.",
            "expected_status": "ANSWERED",
            "must_include": ["India", "transaction logs"],
        },
        {
            "id": "q02",
            "category": "single_doc_lookup",
            "query": "By which annual date must each RDL submit its board-approved KFS compliance certificate, and how long are audit logs retained?",
            "gold_pages": ["SYN_DL_MASTER_2025#p003"],
            "expected_answer": "June 30 every financial year; audit logs must be retained for 8 years.",
            "expected_status": "ANSWERED",
            "must_include": ["June 30", "8 years"],
        },
        {
            "id": "q03",
            "category": "single_doc_lookup",
            "query": "Within how many calendar days must credit bureau updates be transmitted?",
            "gold_pages": ["SYN_DL_MASTER_2025#p003"],
            "expected_answer": "7 calendar days of statement close.",
            "expected_status": "ANSWERED",
            "must_include": ["7"],
        },
        {
            "id": "q04",
            "category": "single_doc_lookup",
            "query": "From what date must lenders deliver the one-page Key Fact Statement in both English and a scheduled regional language?",
            "gold_pages": ["SYN_DL_AMEND_2026#p002"],
            "expected_answer": "2026-10-01",
            "expected_status": "ANSWERED",
            "must_include": ["2026-10-01"],
        },
        {
            "id": "q05",
            "category": "single_doc_lookup",
            "query": "What Performance Bank Guarantee percentage and validity period are required under RFP-GP-2026/88?",
            "gold_pages": ["SYN_SOLAR_RFP_2026#p002"],
            "expected_answer": "5% of total contract value valid for 62 months from commissioning.",
            "expected_status": "ANSWERED",
            "must_include": ["5%", "62"],
        },
        # Table reasoning (atomic tables beat naive chunking!)
        {
            "id": "q06",
            "category": "table_reasoning",
            "query": "In the 2025 Master Direction fee table, what is the ticket size cap and harvest grace window for Agri Input Bridge loans?",
            "gold_pages": ["SYN_DL_MASTER_2025#p002"],
            "expected_answer": "Ticket size cap Rs 1,50,000, max processing fee 1.0%, 15 days harvest grace window.",
            "expected_status": "ANSWERED",
            "must_include": ["1,50,000", "15"],
        },
        {
            "id": "q07",
            "category": "table_reasoning",
            "query": "Under Annex A of SYN-DL-2025/04, what is the max processing fee and ticket size cap for Education Fee Line loans?",
            "gold_pages": ["SYN_DL_MASTER_2025#p002"],
            "expected_answer": "Rs 2,00,000 cap and 1.5% max processing fee.",
            "expected_status": "ANSWERED",
            "must_include": ["2,00,000", "1.5%"],
        },
        {
            "id": "q08",
            "category": "table_reasoning",
            "query": "How many 7.5 HP AC Submersible pumps are being procured and what is the unit ceiling cost and EMD?",
            "gold_pages": ["SYN_SOLAR_RFP_2026#p001"],
            "expected_answer": "25 units, unit ceiling cost Rs 3,35,000, EMD Rs 60,000.",
            "expected_status": "ANSWERED",
            "must_include": ["25", "3,35,000", "60,000"],
        },
        {
            "id": "q09",
            "category": "table_reasoning",
            "query": "What is the unit ceiling cost and quantity for 3 HP DC Surface pumps in tender RFP-GP-2026/88?",
            "gold_pages": ["SYN_SOLAR_RFP_2026#p001"],
            "expected_answer": "40 units at unit ceiling cost Rs 1,65,000 with EMD Rs 28,000.",
            "expected_status": "ANSWERED",
            "must_include": ["40", "1,65,000", "28,000"],
        },
        # Multi-doc synthesis & bilingual/degraded
        {
            "id": "q10",
            "category": "multi_doc_synthesis",
            "query": "For a Nano Personal Credit loan disbursed on 2026-07-01 versus one disbursed on 2026-09-01, which processing fee cap applies to each?",
            "gold_pages": ["SYN_DL_MASTER_2025#p002", "SYN_DL_AMEND_2026#p001", "SYN_DL_AMEND_2026#p002"],
            "expected_answer": "Loan disbursed 2026-07-01 remains under SYN-DL-2025/04 (2.5% cap); loan disbursed 2026-09-01 falls under SYN-DL-2026/11 (1.5% cap).",
            "expected_status": "CONFLICT",
            "must_include": ["2.5%", "1.5%"],
        },
        {
            "id": "q11",
            "category": "multi_doc_synthesis",
            "query": "What capital subsidy percentage, maximum cap, and application window apply to Women SHGs under Gram Urja Micro-Grant 2026 (NOT-SHG-2026/19)?",
            "gold_pages": ["SYN_BILINGUAL_NOTICE_2026#p001", "SYN_BILINGUAL_NOTICE_2026#p002"],
            "expected_answer": "40% capital subsidy capped at Rs 3,20,000; applications open 2026-09-15 to 2026-11-30.",
            "expected_status": "ANSWERED",
            "must_include": ["40%", "3,20,000", "2026-11-30"],
        },
        {
            "id": "q12",
            "category": "multi_doc_synthesis",
            "query": "What is the minimum SHG registration age and which four documents must be submitted under NOT-SHG-2026/19?",
            "gold_pages": ["SYN_BILINGUAL_NOTICE_2026#p001", "SYN_BILINGUAL_NOTICE_2026#p002"],
            "expected_answer": "Minimum 2 years registration; documents are SHG registration certificate, 12 months audited ledger summary, proforma vendor quotation, and Gram Sabha resolution.",
            "expected_status": "ANSWERED",
            "must_include": ["2 years", "audited ledger", "Gram Sabha"],
        },
        # Amendment / conflict traps (CRITICAL for Track 2!)
        {
            "id": "q13",
            "category": "amendment_conflict",
            "query": "What is the mandatory cooling-off period for digital loans across the 2025 Master Direction and the 2026 Amendment?",
            "gold_pages": ["SYN_DL_MASTER_2025#p001", "SYN_DL_AMEND_2026#p001"],
            "expected_answer": "Conflict: SYN-DL-2025/04 specified 3 calendar days, but SYN-DL-2026/11 (effective 2026-08-10) supersedes it with 5 business days.",
            "expected_status": "CONFLICT",
            "must_include": ["3", "5", "SYN-DL-2026/11"],
        },
        {
            "id": "q14",
            "category": "amendment_conflict",
            "query": "What is the grievance redressal resolution SLA for digital lending complaints?",
            "gold_pages": ["SYN_DL_MASTER_2025#p001", "SYN_DL_AMEND_2026#p001"],
            "expected_answer": "Conflict: reduced from 30 calendar days (SYN-DL-2025/04) to 15 business days (SYN-DL-2026/11).",
            "expected_status": "CONFLICT",
            "must_include": ["30", "15"],
        },
        {
            "id": "q15",
            "category": "amendment_conflict",
            "query": "What is the bid submission deadline and minimum annual turnover for RFP-GP-2026/88?",
            "gold_pages": ["SYN_SOLAR_RFP_2026#p001", "SYN_SOLAR_CORR_2026#p001"],
            "expected_answer": "Conflict: original deadline 2026-07-05 and turnover Rs 1.8 Crore were amended by CORR-GP-2026/91 to 2026-07-20 at 17:00 IST and Rs 1.2 Crore.",
            "expected_status": "CONFLICT",
            "must_include": ["2026-07-20", "1.2"],
        },
        {
            "id": "q16",
            "category": "amendment_conflict",
            "query": "What EMD is required for the 5 HP AC Submersible solar pump lot?",
            "gold_pages": ["SYN_SOLAR_RFP_2026#p001", "SYN_SOLAR_CORR_2026#p001"],
            "expected_answer": "Conflict: RFP-GP-2026/88 listed Rs 45,000, superseded by CORR-GP-2026/91 reducing it to Rs 38,000.",
            "expected_status": "CONFLICT",
            "must_include": ["45,000", "38,000"],
        },
        # Unanswerable traps (tests native Patram 1.5 Abstention!)
        {
            "id": "q17",
            "category": "unanswerable_trap",
            "query": "What is the maximum collateral LTV ratio permitted for commercial gold loans in SYN-DL-2026/11?",
            "gold_pages": [],
            "expected_answer": "Not present in the corpus — abstain.",
            "expected_status": "ABSTAIN",
            "must_include": [],
        },
        {
            "id": "q18",
            "category": "unanswerable_trap",
            "query": "Who won the final L1 financial bid award for the 5 HP solar pump tender RFP-GP-2026/88?",
            "gold_pages": [],
            "expected_answer": "Not present in the corpus — only RFP and Corrigendum exist, no award notice.",
            "expected_status": "ABSTAIN",
            "must_include": [],
        },
        {
            "id": "q19",
            "category": "unanswerable_trap",
            "query": "What is the GST HSN code charged on cold-storage compressors under Gram Urja notice NOT-SHG-2026/19?",
            "gold_pages": [],
            "expected_answer": "Not present in the corpus — abstain.",
            "expected_status": "ABSTAIN",
            "must_include": [],
        },
        {
            "id": "q20",
            "category": "unanswerable_trap",
            "query": "What is the exact Aadhaar number of the Nodal Grievance Redressal Officer?",
            "gold_pages": [],
            "expected_answer": "Not present in the corpus (and zero PII exists) — abstain.",
            "expected_status": "ABSTAIN",
            "must_include": [],
        },
    ]


def generate_corpus(out_dir: str | Path) -> Path:
    out_path = Path(out_dir)
    img_dir = out_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    f_title = _load_font(30, bold=True)
    f_h2 = _load_font(23, bold=True)
    f_body = _load_font(20)
    f_body_hi = _load_font(21, indic=True)

    manifest_pages: list[dict[str, Any]] = []
    for spec in _page_spec():
        img, draw, y = _new_canvas(spec["banner_l"], spec["banner_r"])
        y = _draw_wrapped(draw, spec["title"], 75, y, PAGE_W - 150, f_title, fill=(18, 36, 66), line_gap=12)
        draw.line((75, y + 4, PAGE_W - 75, y + 4), fill=(203, 213, 225), width=2)
        y += 28

        for heading, body in spec["sections"]:
            y = _draw_wrapped(draw, heading, 75, y, PAGE_W - 150, f_h2, fill=(30, 58, 95), line_gap=8)
            use_font = f_body_hi if (spec["indic"] and heading.startswith(("1.", "3."))) else f_body
            y = _draw_wrapped(draw, body, 90, y, PAGE_W - 175, use_font, line_gap=12)
            y += 18

        if spec["table"] is not None:
            col_w, headers, rows = spec["table"]
            y = _draw_table(draw, 75, y + 10, col_w, headers, rows)

        if spec["degrade"]:
            img = apply_scan_degradation(
                img,
                rotation_deg=-1.6,
                blur_radius=0.8,
                brightness=0.93,
                contrast=0.86,
                stamp_text=spec["stamp"],
            )
        elif spec["stamp"]:
            img = apply_scan_degradation(
                img,
                rotation_deg=0.0,
                blur_radius=0.0,
                brightness=1.0,
                contrast=1.0,
                stamp_text=spec["stamp"],
            )

        filename = f"{spec['doc_id']}_p{spec['page_no']:03d}.png"
        save_path = img_dir / filename
        img.save(save_path, format="PNG")
        manifest_pages.append(
            {
                "page_id": f"{spec['doc_id']}#p{spec['page_no']:03d}",
                "doc_id": spec["doc_id"],
                "page_no": spec["page_no"],
                "image_path": save_path.as_posix(),
                "degraded_scan": spec["degrade"],
                "has_table": spec["table"] is not None,
                "reference_text_for_debug_only": spec["text_dump"],
            }
        )

    gt = {
        "name": "sandarbh_synthetic_indian_multidoc_v1",
        "license": "CC0-1.0 / MIT (synthetic, zero real PII)",
        "has_indic_font_rendered": _has_indic_font(),
        "pages": manifest_pages,
        "queries": build_ground_truth(),
    }
    gt_path = out_path / "ground_truth.json"
    gt_path.write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build_synthetic_corpus] Wrote {len(manifest_pages)} page PNGs + {len(gt['queries'])} QA items to {out_path}")
    return gt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PII-free synthetic Indian multi-doc test packet.")
    parser.add_argument("--out_dir", default="data/synthetic_corpus")
    args = parser.parse_args()
    generate_corpus(args.out_dir)


if __name__ == "__main__":
    main()
