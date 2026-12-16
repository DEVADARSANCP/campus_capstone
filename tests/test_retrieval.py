"""Tests for search.

These run offline: a fake embedding store returns fixed pseudo-random
vectors, so the tests check the keyword search, clause lookup, fusion and
"newer rule" logic without calling the Gemini API.

Run with:  python -m pytest
"""
import hashlib

import numpy as np
import pytest

from helpdesk import config
from helpdesk.retrieval import Retriever, tokenize

pytestmark = pytest.mark.skipif(
    not config.DOCS_DIR.exists(), reason="data pack not unzipped into data/"
)


class FakeStore:
    """Stands in for EmbeddingStore: same text -> same vector, no API calls."""

    def embed(self, texts):
        vectors = []
        for text in texts:
            seed = int(hashlib.sha1(text.encode()).hexdigest()[:8], 16)
            vectors.append(np.random.default_rng(seed).normal(size=64))
        matrix = np.stack(vectors)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def retriever():
    return Retriever(store=FakeStore())


def ids(hits):
    return [h.chunk.chunk_id for h in hits]


# --- tokenizer ----------------------------------------------------------------

def test_tokenizer_keeps_clause_numbers_whole():
    assert "9.3" in tokenize("What does clause 9.3 say?")
    assert "9" not in tokenize("What does clause 9.3 say?")


def test_tokenizer_normalises_indian_digit_grouping():
    assert "125000" in tokenize("Tuition fee Rs 1,25,000")


def test_tokenizer_drops_stopwords_and_lowercases():
    assert tokenize("What is THE Late Fee") == ["late", "fee"]


# --- clause lookup --------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "What does clause 9.3 say?",
    "Explain section 9.3",
    "what does 9.3 say",
])
def test_named_clause_is_ranked_first(retriever, question):
    hits = retriever.search(question)
    assert hits[0].chunk.chunk_id == "nfit_academic_regulations_r2024#9.3"
    assert hits[0].reason == "clause lookup"


def test_clause_lookup_also_returns_the_circular_that_replaced_it(retriever):
    found = ids(retriever.search("What does clause 3.1 say?"))
    assert "nfit_academic_regulations_r2024#3.1" in found[:3]
    assert "circular_AC-07-2026_attendance#item-1" in found[:3]


def test_a_number_that_is_not_a_clause_is_not_looked_up(retriever):
    # "8.2" here is a CGPA, not clause 8.2
    assert retriever.clause_lookup("My CGPA is 8.2. What is that as a percentage?") == []


# --- keyword search and newer-rule expansion ------------------------------------

def test_bm25_finds_the_refund_table_by_keywords(retriever):
    order = retriever.bm25_ranking("tuition fee refunded withdrawal week 3")
    assert retriever.chunks[order[0]].chunk_id == "nfit_fee_and_refund_policy_2026-27#table-2"


def test_old_clause_in_results_brings_in_the_newer_circular(retriever):
    hits = retriever.search("photocopy answer script counter fee", top_k=1, mode="bm25")
    found = ids(hits)
    assert found[0] in ("nfit_academic_regulations_r2024#7.2", "circular_EX-03-2026_examinations#item-5")
    assert "circular_EX-03-2026_examinations#item-5" in found


def test_refund_rule_brings_in_the_fee_table_it_applies_to(retriever):
    hits = retriever.search("withdrawal refund week 3 tuition", top_k=1, mode="bm25")
    assert hits[0].chunk.chunk_id == "nfit_fee_and_refund_policy_2026-27#table-2"
    linked = [h for h in hits if h.reason == "cross-reference"]
    assert [h.chunk.chunk_id for h in linked] == ["nfit_fee_and_refund_policy_2026-27#table-1"]


def test_cross_references_stay_inside_one_document(retriever):
    # Regulation section 3 (attendance) must not pull in the fee table,
    # which points to section 3 of the fee policy.
    hits = retriever.search("What does clause 3.4 say?", top_k=1)
    assert all(h.reason != "cross-reference" for h in hits)


def test_modes_use_only_their_own_ranking(retriever):
    for hit in retriever.search("late fee per day", mode="bm25"):
        assert "dense" not in hit.ranks
    for hit in retriever.search("late fee per day", mode="dense"):
        assert "bm25" not in hit.ranks
