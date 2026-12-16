"""Tests for the answer step's offline parts: source formatting, citation
mapping and the pipeline's guarantees. No API calls.

Run with:  python -m pytest
"""
from helpdesk.answer import _sources_for, format_sources
from helpdesk.chunking import Chunk
from helpdesk.pipeline import ask
from helpdesk.retrieval import Hit


def make_hit(doc, page, clause, text, superseded_by=None):
    chunk = Chunk(
        chunk_id=f"{doc}#{clause}", doc=doc, page=page, doc_title="Test Doc",
        doc_type="regulations", doc_date="2024-05-14", kind="clause",
        section="3. Attendance", clause=clause, text=text,
        superseded_by=superseded_by or [],
    )
    return Hit(chunk, 0.0)


HITS = [
    make_hit("regs.pdf", 1, "3.1", "3.1 Old rule.", ["Circular No. AC-07/2026 item 1 (2026-06-02)"]),
    make_hit("circular.pdf", 1, "item 1", "1. New rule."),
    make_hit("regs.pdf", 1, "3.2", "3.2 Another clause on the same page."),
]


def test_cited_ids_map_to_doc_and_page_in_citation_order():
    assert _sources_for(["S2", "S1"], HITS) == [
        {"doc": "circular.pdf", "page": 1},
        {"doc": "regs.pdf", "page": 1},
    ]


def test_same_doc_and_page_is_listed_once():
    assert _sources_for(["S1", "S3"], HITS) == [{"doc": "regs.pdf", "page": 1}]


def test_made_up_or_malformed_ids_are_ignored():
    assert _sources_for(["S9", "S0", "banana", ""], HITS) == []


def test_ids_are_read_leniently():
    assert _sources_for([" s2 "], HITS) == [{"doc": "circular.pdf", "page": 1}]


def test_sources_show_id_file_date_and_replacement_note():
    text = format_sources(HITS)
    assert text.startswith("[S1] ")
    assert "[S2] " in text and "[S3] " in text
    assert "file regs.pdf" in text
    assert "dated 2024-05-14" in text
    assert "Replaced by Circular No. AC-07/2026" in text


def test_empty_question_is_declined_without_calling_the_model():
    result = ask("   ")
    assert result["dont_know"] is True
    assert result["sources"] == []
    assert set(result) == {"answer", "sources", "dont_know"}
