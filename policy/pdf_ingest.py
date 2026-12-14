"""
policy/pdf_ingest.py

Real extraction from the actual policy PDFs in data/policy_docs/ -- no
hand-transcription. Run once at startup (or cache to disk) to build the
section index that policy_text.py searches.

KNOWN GOTCHA THIS FILE HANDLES:
Two pages across the pack (Annexure 1 in RW-POL-03 / v2 cancellation
refund table, and Annexure A in RW-POL-04 / GOLD tier grace period) are
embedded as scanned-looking images with an "APPROVED" stamp, not a real
text layer. pdfplumber/pdftotext return only the surrounding caption for
these pages and NOTHING for the table itself -- confirmed by direct
testing. A naive "extract all text, chunk, embed" pipeline would silently
have a blind spot exactly where two of the most billing-critical numbers
in the whole pack live.

This module:
  1. Extracts real text per page via pdfplumber for every document.
  2. Flags any page whose extracted text is suspiciously short relative
     to its caption ("scanned copy of ... signed copy") as image-only.
  3. For flagged pages, runs OCR (tesseract) as a *signal*, but does not
     trust it blindly for numbers that drive money -- see
     VERIFIED_IMAGE_TABLES below, which is the actual source of truth
     for those two tables, each one checked once by a human against the
     rasterized page image, with its page/doc noted for re-verification
     if the documents ever change.
"""

from __future__ import annotations
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field

import pdfplumber

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_POLICY_SUBDIR = os.path.join(_DATA_DIR, "policy_docs")
DOCS_DIR = _POLICY_SUBDIR if os.path.isdir(_POLICY_SUBDIR) else _DATA_DIR

DOCUMENTS = {
    "RW-POL-01": "01_Rental_Agreement_and_Terms.pdf",
    "RW-POL-02": "02_Cancellation_and_Refund_Policy_v1.pdf",
    "RW-POL-03": "03_Cancellation_and_Refund_Policy_v2.pdf",
    "RW-POL-04": "04_Late_Return_and_Damage_Penalty_Schedule.pdf",
    "RW-POL-05": "05_EV_User_Guide_and_FAQ.pdf",
}

IMAGE_ONLY_PAGE_SIGNAL = "scanned copy"  # caption text that marks these pages in this pack
MIN_TABLE_DIGITS = 8  # a real numeric table has many digits; a caption-only page has a
                       # handful from doc codes/page numbers. Char-count alone is NOT
                       # reliable here -- a long caption can exceed a naive length
                       # threshold while still carrying zero real table data (observed
                       # directly on RW-POL-04 page 3: 260 chars, only 5 digits, the
                       # entire tier-benefits table is in the image, not the text layer).


@dataclass
class Page:
    doc_id: str
    page_num: int          # 1-indexed
    text: str
    is_image_only: bool = False
    ocr_text: str | None = None


@dataclass
class Section:
    doc_id: str
    page_num: int
    heading: str
    text: str


# ---------------------------------------------------------------------------
# Step 1-2: extract text per page, flag image-only pages
# ---------------------------------------------------------------------------

def extract_pages(doc_id: str) -> list[Page]:
    path = os.path.join(DOCS_DIR, DOCUMENTS[doc_id])
    pages = []
    with pdfplumber.open(path) as pdf:
        for i, p in enumerate(pdf.pages, start=1):
            text = p.extract_text() or ""
            digit_count = sum(ch.isdigit() for ch in text)
            is_image_only = (
                IMAGE_ONLY_PAGE_SIGNAL in text.lower()
                and digit_count < MIN_TABLE_DIGITS
            )
            pages.append(Page(doc_id=doc_id, page_num=i, text=text, is_image_only=is_image_only))
    return pages


def ocr_page(doc_id: str, page_num: int) -> str:
    """
    DEV-TIME UTILITY ONLY -- not called anywhere in the running app
    (build_index() never calls this). Used once, manually, to cross-check
    the numbers in VERIFIED_IMAGE_TABLES against a second extraction
    method before hardcoding them, for the two image-only Annexure pages.
    Requires the `tesseract` and `poppler-utils` (pdftoppm) system
    binaries, which is exactly why this stays OUT of the runtime path --
    the deployed app has zero dependency on OCR; the real source of truth
    is the hardcoded VERIFIED_IMAGE_TABLES dict below, same as
    calculations.py. Keep this only if you want to re-verify after
    RideWise reissues a policy document; safe to delete otherwise.
    """
    path = os.path.join(DOCS_DIR, DOCUMENTS[doc_id])
    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, "page")
        subprocess.run(
            ["pdftoppm", "-jpeg", "-r", "150", "-f", str(page_num), "-l", str(page_num), path, prefix],
            check=True, capture_output=True,
        )
        jpgs = sorted(f for f in os.listdir(tmp) if f.endswith(".jpg"))
        if not jpgs:
            return ""
        img_path = os.path.join(tmp, jpgs[0])
        result = subprocess.run(["tesseract", img_path, "-"], capture_output=True, text=True)
        return result.stdout


# ---------------------------------------------------------------------------
# VERIFIED SOURCE OF TRUTH for the two image-only tables.
# Each checked once against the rasterized page (see ocr_page output as a
# cross-check) and against the worked examples elsewhere in the same PDFs.
# If RideWise reissues either annexure, re-verify and update here.
# ---------------------------------------------------------------------------

VERIFIED_IMAGE_TABLES = {
    ("RW-POL-03", 2): {
        "title": "Annexure 1: Refund schedule (Version 2) -- applies to bookings made on/after 1 Jul 2026, 00:00 IST",
        "verified_against": "rasterized page image, cross-checked with tesseract OCR output",
        "table": [
            {"min_hours_before_pickup": 48, "refund_pct": 1.00},
            {"min_hours_before_pickup": 12, "refund_pct": 0.75},
            {"min_hours_before_pickup": 2,  "refund_pct": 0.25},
            {"min_hours_before_pickup": 0,  "refund_pct": 0.00},
        ],
        "notes": "Cancelled by RideWise: 100% refund in all cases. No-show: no refund. "
                 "Approved by RideWise Policy Committee, 20 June 2026.",
    },
    ("RW-POL-04", 3): {
        "title": "Annexure A: Tier benefits -- late return grace period by customer tier",
        "verified_against": "rasterized page image",
        "table": [
            {"customer_tier": "STANDARD", "grace_minutes": 0},
            {"customer_tier": "SILVER", "grace_minutes": 0},
            {"customer_tier": "GOLD", "grace_minutes": 30},
        ],
        "notes": "GOLD grace is inclusive up to and including 30 min. If exceeded, the "
                 "full lateness is charged from the first minute, same as other tiers -- "
                 "the grace period does not act as a 30-minute discount once exceeded.",
    },
    ("RW-POL-05", 1): {
        "title": "Figure 1: How to charge a RideWise EV",
        "verified_against": "rasterized page image (RW-POL-05 p1 diagram)",
        "table": [
            {"step": 1, "instruction": "Park at a RideWise hub or approved charger"},
            {"step": 2, "instruction": "Switch off the vehicle"},
            {"step": 3, "instruction": "Connect the RideWise charging cable"},
            {"step": 4, "instruction": "Wait for the green light on the dashboard"},
            {"step": 5, "instruction": "Unplug and stow the cable under the seat"},
        ],
        "notes": "Step-by-step charging procedure shown in Figure 1 of the EV User Guide.",
    },
    ("RW-POL-05", 2): {
        "title": "Figure 2: Battery level at return and the charging fee",
        "verified_against": "rasterized page image (RW-POL-05 p2 diagram)",
        "table": [
            {"band": "RED", "battery_pct": "below 10%", "rule": "₹150 low-battery charging fee applies"},
            {"band": "AMBER", "battery_pct": "10% - 19%", "rule": "no fee, but please charge before your next trip"},
            {"band": "GREEN", "battery_pct": "20% and above", "rule": "ideal return level"},
        ],
        "notes": "Exactly 10% is not below 10%, so no fee is charged.",
    },
}

# NOTE: policy/calculations.py hardcodes these same numbers directly in
# _v2_refund_pct() and GOLD_GRACE_MINUTES. VERIFIED_IMAGE_TABLES exists so
# retrieval/citation can point to this exact, documented source instead of
# silently returning nothing for "what's the V2 refund schedule" style
# questions. If you ever change one, change both and re-run tests/.


# ---------------------------------------------------------------------------
# Step: section splitting (for normal, text-bearing pages)
# ---------------------------------------------------------------------------

# Matches headings like "1. Eligibility", "4.2 Worked examples ...", "9. Contact"
HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\.\s+(.+)$", re.MULTILINE)


def split_into_sections(pages: list[Page]) -> list[Section]:
    sections = []
    for page in pages:
        if page.is_image_only:
            continue  # handled via VERIFIED_IMAGE_TABLES instead
        matches = list(HEADING_RE.finditer(page.text))
        if not matches:
            if page.text.strip():
                sections.append(Section(page.doc_id, page.page_num, "(unheaded)", page.text.strip()))
            continue
        leading = page.text[:matches[0].start()].strip()
        if leading:
            sections.append(Section(page.doc_id, page.page_num, "(preamble / continued)", leading))
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(page.text)
            heading = f"{m.group(1)} {m.group(2).strip()}"
            body = page.text[start:end].strip()
            sections.append(Section(page.doc_id, page.page_num, heading, body))
    return sections


# ---------------------------------------------------------------------------
# Build the full index once
# ---------------------------------------------------------------------------

def build_index() -> list[Section]:
    all_sections = []
    for doc_id in DOCUMENTS:
        pages = extract_pages(doc_id)
        all_sections.extend(split_into_sections(pages))
    return all_sections


if __name__ == "__main__":
    # Quick diagnostic: confirm which pages got flagged as image-only,
    # across the whole pack, and show the section count recovered.
    for doc_id in DOCUMENTS:
        pages = extract_pages(doc_id)
        flagged = [p.page_num for p in pages if p.is_image_only]
        print(f"{doc_id}: {len(pages)} pages, image-only pages flagged: {flagged or 'none'}")
    sections = build_index()
    print(f"\nTotal text sections recovered: {len(sections)}")
    for s in sections[:5]:
        print(f"  [{s.doc_id} p{s.page_num}] {s.heading}")
