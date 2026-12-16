"""Tests for document loading and chunking.

They check the properties the help desk depends on: every clause is its own
chunk on the right page, tables stay whole, dates are read correctly, and the
circulars are linked to the clauses they replace.

Run with:  python -m pytest
(needs the data pack unzipped in data/)
"""
import pytest

from helpdesk import config
from helpdesk.chunking import build_chunks

pytestmark = pytest.mark.skipif(
    not config.DOCS_DIR.exists(), reason="data pack not unzipped into data/"
)

REGS = "nfit_academic_regulations_r2024.pdf"
FEES = "nfit_fee_and_refund_policy_2026-27.pdf"
AC07 = "circular_AC-07-2026_attendance.pdf"
EX03 = "circular_EX-03-2026_examinations.pdf"


@pytest.fixture(scope="module")
def chunks():
    return build_chunks()


def find(chunks, doc, clause):
    matches = [c for c in chunks if c.doc == doc and c.clause == clause]
    assert len(matches) == 1, f"expected exactly one chunk for {doc} {clause}"
    return matches[0]


def test_documents_have_their_own_dates(chunks):
    dates = {c.doc: c.doc_date for c in chunks}
    assert dates == {
        REGS: "2024-05-14",
        FEES: "2026-04-01",
        AC07: "2026-06-02",
        EX03: "2026-11-10",
    }


def test_no_boilerplate_left_in_chunks(chunks):
    for chunk in chunks:
        assert "fictional institute" not in chunk.text.lower()


@pytest.mark.parametrize(
    "clause, page, must_contain",
    [
        ("4.3", 1, "at least 24 out of 60"),
        ("6.4", 2, "(CGPA - 0.5) x 10"),
        ("9.3", 3, "Second offence"),
        ("11.1", 3, "160 credits"),
    ],
)
def test_each_regulation_clause_is_one_chunk_on_the_right_page(chunks, clause, page, must_contain):
    chunk = find(chunks, REGS, clause)
    assert chunk.page == page
    assert chunk.text.startswith(clause + " ")
    assert must_contain in chunk.text


def test_clause_that_spans_two_lines_is_joined(chunks):
    # 2.1 wraps onto a second line in the PDF ("... due by 5 January 2027.")
    assert "due by 5 January 2027" in find(chunks, FEES, "2.1").text


def test_refund_table_is_one_whole_chunk(chunks):
    tables = [c for c in chunks if c.doc == FEES and "Tuition fee refunded" in c.text]
    assert len(tables) == 1
    table = tables[0]
    assert table.kind == "table"
    for row in ["Before the first day of classes", "week 3 or week 4", "50%", "After week 6"]:
        assert row in table.text
    # the sentence that explains how weeks are counted travels with the table
    assert "Weeks are counted" in table.text


def test_grade_table_is_one_whole_chunk_with_its_notes(chunks):
    tables = [c for c in chunks if c.doc == REGS and c.kind == "table"]
    assert len(tables) == 1
    grade = tables[0]
    assert grade.page == 2
    assert grade.section == "5. Grades"
    assert "| 90 to 100 | O (Outstanding) | 10 |" in grade.text
    assert "AB (Absent)" in grade.text
    assert "DT - detained" in grade.text


def test_fee_table_keeps_its_section(chunks):
    fee_table = next(c for c in chunks if c.doc == FEES and "Amount per semester" in c.text)
    assert fee_table.section == "1. Fees for each semester (B.Tech)"
    assert "Rs 1,25,000" in fee_table.text


def test_circular_items_record_what_they_replace(chunks):
    assert find(chunks, AC07, "item 1").replaces == ["3.1"]
    assert find(chunks, AC07, "item 2").replaces == ["3.3"]
    assert find(chunks, AC07, "item 3").replaces == ["3.5"]
    assert find(chunks, AC07, "item 4").replaces == []
    assert find(chunks, EX03, "item 5").replaces == ["7.2", "7.3"]


def test_replaced_clauses_point_to_the_newer_circular(chunks):
    assert "AC-07/2026" in find(chunks, REGS, "3.1").superseded_by[0]
    assert "EX-03/2026" in find(chunks, REGS, "7.2").superseded_by[0]
    assert "EX-03/2026" in find(chunks, REGS, "7.3").superseded_by[0]
    # clauses the circulars leave alone stay unmarked
    for clause in ["3.2", "3.4", "3.6", "7.4"]:
        assert find(chunks, REGS, clause).superseded_by == []


def test_fee_table_records_its_see_section_references(chunks):
    fee_table = next(c for c in chunks if c.doc == FEES and "Amount per semester" in c.text)
    assert fee_table.refers_to == ["3", "4", "5"]
    assert find(chunks, FEES, "3.1").section_number == "3"


def test_chunk_ids_are_unique(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
