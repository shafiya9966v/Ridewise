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


def search_clauses(keyword: str) -> list[SearchResult]:
    """Case-insensitive substring match over heading+text. Fine for a
    27-section corpus; swap for embeddings only if the document pack
    grows to the point this misses paraphrases often in practice."""
    kw = keyword.lower()
    return [r for r in _ALL_RESULTS if kw in r.heading.lower() or kw in r.text.lower()]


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
