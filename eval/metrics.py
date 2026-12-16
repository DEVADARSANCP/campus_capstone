"""Scoring functions for the evaluation. Pure Python, no API calls.

Three groups of metrics:

1. Answer metrics: the same rules as the data pack's score.py.
   - correct: not declined, and every must_include group has one option in the answer
     (case-insensitive, digit-grouping commas removed: "1,25,000" == "125000")
   - source:  at least one cited {doc, page} matches an expected source
   - declined: dont_know is true (decline questions only)

2. Retrieval metrics: did search find the right page before the model answered?
   Measured on the chunks that were handed to the model, against the expected
   (doc, page) pairs. This separates search failures from answer failures.
   - hit@k:    at least one expected page is among the retrieved chunks
   - recall@k: share of expected pages that were retrieved
   - MRR:      1 / rank of the first chunk from an expected page (0 if none)

3. Judge metrics (computed in eval/judge.py, averaged here):
   - groundedness:      answers whose claims all appear in the retrieved chunks
   - faithfulness:      answers whose claims all appear in the chunks they cite
   - matches_reference: answers that agree with the test set's reference answer

4. Decline metrics:
   - false refusal:   an answerable question that was declined
   - missed decline:  a decline question that was answered (a likely hallucination)
"""
import re
import statistics


# --- answer metrics (identical rules to score.py) --------------------------------

def normalise(text) -> str:
    text = str(text).lower()
    return re.sub(r"(?<=\d),(?=\d)", "", text)          # 1,250 -> 1250


def group_found(options: list[str], answer: str) -> bool:
    return any(normalise(option) in normalise(answer) for option in options)


def is_correct(question: dict, result: dict) -> bool:
    return (not result.get("dont_know")) and all(
        group_found(group, result.get("answer", "")) for group in question["must_include"]
    )


def source_ok(expected: list[dict], cited: list[dict]) -> bool:
    for e in expected:
        for c in cited or []:
            same_doc = str(c.get("doc", "")).strip().lower() == e["doc"].lower()
            if same_doc and (e.get("page") is None or c.get("page") == e["page"]):
                return True
    return False


def official_points(rows: list[dict]) -> dict:
    """The 50-point score, computed exactly as score.py does."""
    def share(key):
        values = [r[key] for r in rows if r[key] is not None]
        return sum(values) / len(values) if values else 0.0

    answerable = [r for r in rows if r["kind"] != "decline"]
    attempted = (sum(not r["dont_know"] for r in answerable) / len(answerable)) if answerable else 1.0
    points = {
        "correct answers (30)": 30 * share("correct"),
        "right sources (10)": 10 * share("source"),
        "knows when to say no (10)": 10 * share("declined") * attempted,
    }
    points["total (50)"] = sum(points.values())
    return points


# --- retrieval metrics -----------------------------------------------------------

def retrieval_metrics(expected: list[dict], retrieved: list[tuple[str, int]]) -> dict:
    """hit, recall and reciprocal rank of the expected pages in the retrieved list.

    expected:  [{"doc": ..., "page": ...}]
    retrieved: [(doc, page), ...] in rank order (one entry per retrieved chunk)
    """
    wanted = {(e["doc"].lower(), e["page"]) for e in expected}
    got = [(doc.lower(), page) for doc, page in retrieved]
    found = wanted & set(got)
    first = next((rank for rank, pair in enumerate(got, start=1) if pair in wanted), None)
    return {
        "hit": bool(found),
        "recall": len(found) / len(wanted) if wanted else 0.0,
        "rr": 1.0 / first if first else 0.0,
        "first_rank": first,
    }


# --- summaries -------------------------------------------------------------------

def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def latency_summary(seconds: list[float]) -> dict:
    if not seconds:
        return {}
    ordered = sorted(seconds)
    p90_index = max(0, round(0.9 * len(ordered)) - 1)
    return {
        "mean_s": round(statistics.mean(ordered), 2),
        "median_s": round(statistics.median(ordered), 2),
        "p90_s": round(ordered[p90_index], 2),
        "max_s": round(ordered[-1], 2),
    }


def summarise(rows: list[dict]) -> dict:
    """Aggregate per-question rows into the headline numbers."""
    answerable = [r for r in rows if r["kind"] != "decline"]
    declines = [r for r in rows if r["kind"] == "decline"]
    with_sources = [r for r in answerable if r.get("retrieval")]
    judged = [r for r in rows if r.get("judge")]

    summary = {
        "questions": len(rows),
        "answerable": len(answerable),
        "decline_questions": len(declines),
        "official": official_points(rows),
        "answer_accuracy": mean([r["correct"] for r in answerable]),
        "source_accuracy": mean([r["source"] for r in answerable]),
        "decline_accuracy": mean([r["declined"] for r in declines]),
        "false_refusals": sum(r["dont_know"] for r in answerable),
        "missed_declines": sum(not r["dont_know"] for r in declines),
        "retrieval": {
            "hit@k": mean([r["retrieval"]["hit"] for r in with_sources]),
            "recall@k": mean([r["retrieval"]["recall"] for r in with_sources]),
            "mrr": mean([r["retrieval"]["rr"] for r in with_sources]),
        },
        "latency": latency_summary([r["seconds"] for r in rows]),
    }
    if judged:
        answered = [r for r in judged if r["judge"].get("faithful") is not None]
        grounded = [r for r in judged if r["judge"].get("grounded") is not None]
        graded = [r for r in judged if r["judge"].get("matches_reference") is not None]
        summary["judge"] = {
            "groundedness": mean([r["judge"]["grounded"] for r in grounded]),
            "faithfulness": mean([r["judge"]["faithful"] for r in answered]),
            "matches_reference": mean([r["judge"]["matches_reference"] for r in graded]),
            "judged": len(judged),
        }
    return summary


def by_category(rows: list[dict]) -> dict:
    """Pass rate per hard case. A row passes if it is correct (and cited right)
    for answerable questions, or declined for decline questions."""
    groups: dict[str, list[bool]] = {}
    for r in rows:
        passed = r["declined"] if r["kind"] == "decline" else (r["correct"] and r["source"])
        groups.setdefault(r["hard_case"] or "plain", []).append(bool(passed))
    return {name: {"passed": sum(v), "total": len(v)} for name, v in sorted(groups.items())}
