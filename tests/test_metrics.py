"""Tests for the evaluation metrics (pure functions, no API calls)."""
from eval import metrics

Q_DOC = {"id": "X1", "kind": "document", "must_include": [["50%", "half"], ["62500"]],
         "sources": [{"doc": "fees.pdf", "page": 1}]}


def test_correct_needs_every_group_and_ignores_digit_commas():
    assert metrics.is_correct(Q_DOC, {"answer": "Half, i.e. Rs 62,500", "dont_know": False})
    assert not metrics.is_correct(Q_DOC, {"answer": "50% back", "dont_know": False})


def test_a_declined_answer_is_never_correct():
    assert not metrics.is_correct(Q_DOC, {"answer": "50% = Rs 62,500", "dont_know": True})


def test_source_match_is_case_insensitive_and_checks_page():
    assert metrics.source_ok(Q_DOC["sources"], [{"doc": "FEES.pdf", "page": 1}])
    assert not metrics.source_ok(Q_DOC["sources"], [{"doc": "fees.pdf", "page": 2}])
    assert not metrics.source_ok(Q_DOC["sources"], [])


def test_retrieval_metrics_rank_and_recall():
    expected = [{"doc": "a.pdf", "page": 2}, {"doc": "a.pdf", "page": 3}]
    m = metrics.retrieval_metrics(expected, [("b.pdf", 1), ("a.pdf", 2), ("a.pdf", 2)])
    assert m == {"hit": True, "recall": 0.5, "rr": 0.5, "first_rank": 2}
    assert metrics.retrieval_metrics(expected, [("b.pdf", 1)])["rr"] == 0.0


def row(kind, correct=None, source=None, declined=None, dont_know=False):
    return {"kind": kind, "correct": correct, "source": source, "declined": declined,
            "dont_know": dont_know, "hard_case": None, "seconds": 1.0}


def test_official_points_match_score_py_rules():
    rows = [row("document", True, True), row("document", False, True),
            row("decline", declined=True, dont_know=True), row("decline", declined=False)]
    points = metrics.official_points(rows)
    assert points["correct answers (30)"] == 15.0
    assert points["right sources (10)"] == 10.0
    assert points["knows when to say no (10)"] == 5.0
    assert points["total (50)"] == 30.0


def test_declining_everything_earns_no_decline_points():
    rows = [row("document", False, False, dont_know=True),
            row("decline", declined=True, dont_know=True)]
    assert metrics.official_points(rows)["knows when to say no (10)"] == 0.0


def test_summary_counts_false_refusals_and_missed_declines():
    rows = [row("document", False, False, dont_know=True), row("document", True, True),
            row("decline", declined=False, dont_know=False)]
    s = metrics.summarise(rows)
    assert s["false_refusals"] == 1
    assert s["missed_declines"] == 1


def test_latency_summary():
    lat = metrics.latency_summary([1.0, 2.0, 3.0, 4.0, 10.0])
    assert lat["median_s"] == 3.0 and lat["max_s"] == 10.0 and lat["mean_s"] == 4.0
