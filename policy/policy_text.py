"""
policy/policy_text.py  (Option B: real document retrieval)

Builds an in-memory index from the ACTUAL PDFs in data/policy_docs/ via
policy/pdf_ingest.py, and searches it by keyword. No hand-transcription
of policy text -- every answer traces back to a real extracted page, or
(for the two image-only Annexure pages) the explicitly verified table in
pdf_ingest.VERIFIED_IMAGE_TABLES.

Index is built once at import time. For a 27-page, 5-document pack this
is instant; cache to disk only if the pack grows much larger.
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
import re

from .pdf_ingest import build_index, Section, VERIFIED_IMAGE_TABLES
from .calculations import cancellation_policy_version


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    page_num: int
    heading: str
    text: str
    is_verified_table: bool = False


_SECTIONS: list[Section] = build_index()


def _sections_as_results() -> list[SearchResult]:
    out = [SearchResult(s.doc_id, s.page_num, s.heading, s.text) for s in _SECTIONS]
    for (doc_id, page_num), table in VERIFIED_IMAGE_TABLES.items():
        out.append(SearchResult(
            doc_id=doc_id,
            page_num=page_num,
            heading=table["title"],
            text=f"{table['notes']}\nTable data: {table['table']}",
            is_verified_table=True,
        ))
    return out


_ALL_RESULTS: list[SearchResult] = _sections_as_results()

_STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
              "in", "is", "it", "of", "on", "or", "the", "to", "what", "when", "with"}
_TOKEN_ALIASES = {
    "v1": ("v1", "version 1", "rw-pol-02"),
    "v2": ("v2", "version 2", "rw-pol-03"),
    "gst": ("gst", "18%"),
    "ev": ("ev", "electric"),
    "kyc": ("kyc", "know your customer"),
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9%]+", text.lower())
    meaningful = [t for t in tokens if t not in _STOPWORDS]
    return meaningful or tokens


def search_clauses(keyword: str) -> list[SearchResult]:
    """Case-insensitive substring + token match over doc_id+heading+text,
    ranked by exact match then token coverage."""
    kw = keyword.strip().lower()
    if not kw:
        return []

    tokens = _tokenize(kw)
    scored: list[tuple[int, int, SearchResult]] = []
    for idx, r in enumerate(_ALL_RESULTS):
        haystack = f"{r.doc_id} {r.heading} {r.text}".lower()
        exact = 1 if kw in haystack else 0
        matched = 0
        for tok in tokens:
            variants = _TOKEN_ALIASES.get(tok, (tok,))
            if any(v in haystack for v in variants):
                matched += 1
        if exact or matched == len(tokens) or (len(tokens) >= 3 and matched >= len(tokens) - 1):
            scored.append((exact * 100 + matched, -idx, r))

    scored.sort(reverse=True)
    return [item[2] for item in scored]


def get_applicable_cancellation_clause(booked_at: datetime):
    """
    Returns the correct cancellation-refund section for a given booking's
    booked_at, mirroring calculations.cancellation_policy_version so text
    answers and calculated answers can never disagree on which version
    applies. V2's actual numbers live only in the verified image table
    (see module docstring), so for V2 we return that instead of the
    caption-only extracted section.
    """
    version = cancellation_policy_version(booked_at)
    if version == "V1":
        matches = [r for r in _ALL_RESULTS if r.doc_id == "RW-POL-02"]
        for r in matches:
            if "cancellation by the customer" in r.heading.lower():
                return r
        return matches[0] if matches else None
    else:
        for r in _ALL_RESULTS:
            if r.doc_id == "RW-POL-03" and r.is_verified_table:
                return r
        raise RuntimeError("V2 refund table not found in index -- check VERIFIED_IMAGE_TABLES")


def all_sections() -> list[SearchResult]:
    return list(_ALL_RESULTS)


if __name__ == "__main__":
    print(f"Indexed {len(_ALL_RESULTS)} sections "
          f"({sum(1 for r in _ALL_RESULTS if r.is_verified_table)} from verified image tables).\n")
    for kw in ["late", "deposit", "no-show", "V2", "battery"]:
        hits = search_clauses(kw)
        print(f"search('{kw}') -> {len(hits)} hits: "
              f"{[f'{h.doc_id} p{h.page_num}' for h in hits]}")
