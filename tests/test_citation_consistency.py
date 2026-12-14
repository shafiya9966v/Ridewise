"""
Guards against citation drift: every "RW-POL-xx" label hardcoded as a
tool's "source" string in assistant/tools.py must point at a document
that was actually ingested (has real extracted sections, or a verified
image table) -- not a typo'd code, a renamed file, or a doc that failed
to parse silently.

This does NOT verify that the calculation logic itself is semantically
correct for that clause (that's what test_calculations.py is for) -- it
only catches "this citation points at nothing real", which is the
cheaper, narrower claim.
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from policy.pdf_ingest import DOCUMENTS
from policy.policy_text import all_sections, search_clauses

TOOLS_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "assistant", "tools.py")

DOC_CODE_RE = re.compile(r"RW-POL-\d\d")


def _doc_codes_cited_in_tools_py() -> set[str]:
    with open(TOOLS_PY, encoding="utf-8") as f:
        src = f.read()
    # Only look inside quoted strings that mention a doc code, so we don't
    # pick up stray matches from comments/docstrings outside citation labels.
    quoted = re.findall(r'"([^"]*RW-POL-\d\d[^"]*)"', src)
    codes = set()
    for q in quoted:
        codes.update(DOC_CODE_RE.findall(q))
    return codes


def _ingested_doc_codes() -> set[str]:
    sections = all_sections()
    return {s.doc_id for s in sections}


def test_every_cited_doc_code_is_a_known_document():
    cited = _doc_codes_cited_in_tools_py()
    assert cited, "No RW-POL doc codes found in tools.py -- regex likely broken, check manually"
    unknown = cited - set(DOCUMENTS.keys())
    assert not unknown, (
        f"tools.py cites doc code(s) {unknown} that don't exist in "
        f"pdf_ingest.DOCUMENTS {set(DOCUMENTS.keys())} -- typo or renamed file?"
    )


def test_every_cited_doc_code_was_actually_ingested():
    """Catches the case where a doc code is spelled correctly and exists
    in DOCUMENTS, but its PDF produced zero indexed sections (e.g. every
    page got misclassified as image-only, or extraction silently failed)."""
    cited = _doc_codes_cited_in_tools_py()
    ingested = _ingested_doc_codes()
    missing = cited - ingested
    assert not missing, (
        f"tools.py cites doc code(s) {missing} but policy_text has NO indexed "
        f"sections (text or verified table) for them -- a citation pointing at "
        f"a document with zero recoverable content is as good as a broken link."
    )


def test_all_five_documents_contributed_at_least_one_section():
    """Sanity check on the ingestion pipeline itself, independent of what
    tools.py happens to cite: every document in the pack should show up
    somewhere in the index, or we have a silent extraction gap."""
    ingested = _ingested_doc_codes()
    for code in DOCUMENTS:
        assert code in ingested, (
            f"{code} ({DOCUMENTS[code]}) produced NO sections at all -- "
            f"check pdf_ingest heuristics against this specific PDF."
        )


def test_previously_dropped_clauses_and_figures_are_searchable():
    assert any(h.doc_id == "RW-POL-01" and "18%" in h.text for h in search_clauses("18%"))
    assert any(h.doc_id == "RW-POL-03" for h in search_clauses("V2"))
    assert any(h.doc_id == "RW-POL-04" and "Ultraviolette F77" in h.text for h in search_clauses("Ultraviolette F77"))
    assert any(h.doc_id == "RW-POL-05" and "stow the cable" in h.text for h in search_clauses("how to charge EV"))
    assert any(h.doc_id == "RW-POL-05" and "AMBER" in h.text for h in search_clauses("ideal return level"))
    assert any(h.doc_id == "RW-POL-04" and "GOLD" in h.text for h in search_clauses("late return grace period"))


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {t.__name__}: {e}")
            failed += 1
        except Exception:
            print(f"ERROR {t.__name__}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
