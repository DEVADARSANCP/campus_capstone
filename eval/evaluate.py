"""Evaluate the help desk on a test set and save a report.

Usage:
    python eval/evaluate.py                                   # own test set, full evaluation
    python eval/evaluate.py --questions data/questions/sample_questions.json
    python eval/evaluate.py --mode bm25 --label bm25-only     # an experiment
    python eval/evaluate.py --no-judge                        # skip the LLM judge (faster)

For every question it runs the real pipeline (ask_detailed) and records:
- the official 50-point score (same rules as the data pack's score.py, and
  cross-checked against score.py itself when data/score.py is present)
- answer, source and decline accuracy, false refusals and missed declines
- retrieval quality before the model: hit@k, recall@k and MRR of the expected pages
- an LLM judge's verdict: is the answer faithful to the cited sources, and
  does it match the reference answer?
- pass rate per hard case, and latency

The report is printed and saved as JSON in eval/reports/, so runs with
different settings can be compared in eval/experiments.md.
"""
import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # so "python eval/evaluate.py" can import helpdesk

from eval import metrics                       # noqa: E402
from eval.judge import judge                   # noqa: E402
from helpdesk import config                    # noqa: E402
from helpdesk.pipeline import ask_detailed     # noqa: E402
from helpdesk.retrieval import get_retriever   # noqa: E402

REPORTS_DIR = ROOT / "eval" / "reports"


def split_sources(answer) -> tuple[list[str], list[str]]:
    """Texts of the retrieved chunks, split into (cited by the answer, not cited)."""
    cited_numbers = set()
    for source_id in answer.cited_ids:
        number = source_id.strip().upper().lstrip("S")
        if number.isdigit():
            cited_numbers.add(int(number))
    cited, other = [], []
    for n, hit in enumerate(answer.hits, start=1):
        text = f"{hit.chunk.header}\n{hit.chunk.text}"
        (cited if n in cited_numbers else other).append(text)
    return cited, other


def evaluate_question(q: dict, mode: str, top_k: int, use_judge: bool) -> dict:
    """Run one question through the pipeline and score every metric for it."""
    started = time.time()
    try:
        answer = ask_detailed(q["question"], top_k=top_k, mode=mode)
        error = None
    except Exception as exc:  # noqa: BLE001 - one failure must not stop the evaluation
        answer, error = None, f"{type(exc).__name__}: {exc}"
    seconds = time.time() - started

    result = answer.to_dict() if answer else {"answer": "", "sources": [], "dont_know": True}
    is_decline = q["kind"] == "decline"

    row = {
        "id": q["id"],
        "kind": q["kind"],
        "hard_case": q.get("hard_case"),
        "question": q["question"],
        "expected": q.get("answer", ""),
        **result,
        "correct": None if is_decline else metrics.is_correct(q, result),
        "source": None if is_decline else metrics.source_ok(q["sources"], result["sources"]),
        "declined": bool(result["dont_know"]) if is_decline else None,
        "retrieved": [h.chunk.chunk_id for h in answer.hits] if answer else [],
        "cited_ids": answer.cited_ids if answer else [],
        "working": answer.working if answer else "",
        "seconds": round(seconds, 2),
        "error": error,
    }

    if answer and q.get("sources"):
        row["retrieval"] = metrics.retrieval_metrics(
            q["sources"], [(h.chunk.doc, h.chunk.page) for h in answer.hits]
        )

    # The judge grades answered, answerable questions: declines have no claims to check.
    if use_judge and answer and not is_decline and not result["dont_know"]:
        cited, other = split_sources(answer)
        try:
            row["judge"] = judge(q["question"], result["answer"], cited, other, q.get("answer", ""))
        except Exception as exc:  # noqa: BLE001
            row["judge"] = {"faithful": None, "grounded": None, "matches_reference": None, "error": str(exc)}
    return row


def official_cross_check(questions: list[dict], rows: list[dict]) -> dict | None:
    """Score the same results with the data pack's own score.py, if it is there."""
    scorer_path = config.DATA_DIR / "score.py"
    if not scorer_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("pack_score", scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    results = [{k: r[k] for k in ("id", "question", "answer", "sources", "dont_know")} for r in rows]
    _, points = scorer.score(questions, results)
    return points


def print_report(summary: dict, categories: dict, rows: list[dict], cross_check: dict | None) -> None:
    def pct(value):
        return "  n/a" if value is None else f"{100 * value:5.1f}%"

    print("\n=== Official score (score.py rules) ===")
    for name, value in summary["official"].items():
        print(f"  {name:28s} {value:5.1f}")
    if cross_check is not None:
        same = all(abs(cross_check[k] - summary["official"][k]) < 1e-9 for k in cross_check)
        print(f"  cross-check with data/score.py: {'identical' if same else 'MISMATCH ' + str(cross_check)}")

    print("\n=== Answers ===")
    print(f"  answer accuracy       {pct(summary['answer_accuracy'])}  ({summary['answerable']} answerable)")
    print(f"  source accuracy       {pct(summary['source_accuracy'])}")
    print(f"  decline accuracy      {pct(summary['decline_accuracy'])}  ({summary['decline_questions']} decline questions)")
    print(f"  false refusals        {summary['false_refusals']}")
    print(f"  missed declines       {summary['missed_declines']}")

    r = summary["retrieval"]
    print("\n=== Retrieval (before the model) ===")
    print(f"  hit@k {pct(r['hit@k'])}   recall@k {pct(r['recall@k'])}   MRR {r['mrr']:.3f}" if r["mrr"] is not None else "  n/a")

    if "judge" in summary:
        j = summary["judge"]
        print("\n=== LLM judge ===")
        print(f"  grounded in retrieved text {pct(j['groundedness'])}   (not grounded = hallucination)")
        print(f"  faithful to cited sources  {pct(j['faithfulness'])}   (grounded but not faithful = citation gap)")
        print(f"  matches reference answer   {pct(j['matches_reference'])}   ({j['judged']} answers judged)")

    print("\n=== By hard case ===")
    for name, c in categories.items():
        print(f"  {name:34s} {c['passed']}/{c['total']}")

    lat = summary["latency"]
    print("\n=== Latency ===")
    print(f"  mean {lat['mean_s']}s   median {lat['median_s']}s   p90 {lat['p90_s']}s   max {lat['max_s']}s")

    failures = [
        row for row in rows
        if (row["kind"] == "decline" and not row["declined"])
        or (row["kind"] != "decline" and not (row["correct"] and row["source"]))
        or (row.get("judge") and False in (row["judge"].get("faithful"), row["judge"].get("grounded")))
    ]
    print(f"\n=== Questions to look at ({len(failures)}) ===")
    for row in failures:
        print(f"\n  {row['id']} [{row['hard_case']}] {row['question']}")
        print(f"    expected: {row['expected']}")
        print(f"    got:      {'(declined) ' if row['dont_know'] else ''}{row['answer']}")
        print(f"    correct={row['correct']} source={row['source']} declined={row['declined']} "
              f"cited={row['sources']}")
        if row.get("retrieval"):
            print(f"    retrieval: first relevant rank = {row['retrieval']['first_rank']}")
        verdict = row.get("judge") or {}
        if verdict.get("ungrounded_claims"):
            print(f"    HALLUCINATION (in no retrieved source): {verdict['ungrounded_claims']}")
        if verdict.get("unsupported_by_cited"):
            print(f"    citation gap (true but not cited): {verdict['unsupported_by_cited']}")
        if row.get("error"):
            print(f"    error: {row['error']}")


def run_retrieval_only(questions: list[dict], questions_path: Path, mode: str, top_k: int, label: str) -> None:
    """Measure search alone: which expected pages reach the model, and how high.

    Cheap enough to compare search settings often: only question embeddings
    are needed (and those are cached), no answer or judge calls.
    """
    retriever = get_retriever()
    rows = []
    for q in questions:
        if not q.get("sources"):
            continue                       # decline questions have no expected page
        hits = retriever.search(q["question"], top_k=top_k, mode=mode)
        m = metrics.retrieval_metrics(q["sources"], [(h.chunk.doc, h.chunk.page) for h in hits])
        rows.append({"id": q["id"], "hard_case": q.get("hard_case"), **m,
                     "retrieved": [h.chunk.chunk_id for h in hits]})

    summary = {
        "questions": len(rows),
        "hit@k": metrics.mean([r["hit"] for r in rows]),
        "recall@k": metrics.mean([r["recall"] for r in rows]),
        "mrr": metrics.mean([r["rr"] for r in rows]),
        "rank_1": sum(r["first_rank"] == 1 for r in rows),
    }
    print(f"\n=== Retrieval only: mode={mode} top_k={top_k} on {questions_path.name} ===")
    print(f"  hit@k {100 * summary['hit@k']:.1f}%   recall@k {100 * summary['recall@k']:.1f}%   "
          f"MRR {summary['mrr']:.3f}   right page ranked 1st: {summary['rank_1']}/{len(rows)}")
    print("  first relevant rank per question: "
          + " ".join(f"{r['id']}:{r['first_rank'] or '-'}" for r in rows))

    label = label or f"retrieval-{mode}-k{top_k}"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{questions_path.stem}_{label}.json"
    report = {"run": {"timestamp": datetime.now().isoformat(timespec="seconds"), "label": label,
                      "questions_file": questions_path.as_posix(), "mode": mode, "top_k": top_k,
                      "retrieval_only": True, "embed_model": config.EMBED_MODEL, "rrf_k": config.RRF_K},
              "summary": summary, "rows": rows}
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"  report: {out.relative_to(ROOT).as_posix()}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Evaluate the NFIT help desk.")
    parser.add_argument("--questions", default=str(ROOT / "eval" / "test_set.json"))
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "bm25"])
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument("--label", default="", help="short name for this run, used in the report file name")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="only measure search (hit@k, recall@k, MRR); no answer model calls")
    args = parser.parse_args()

    questions_path = Path(args.questions)
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    retriever = get_retriever()

    if args.retrieval_only:
        run_retrieval_only(questions, questions_path, args.mode, args.top_k, args.label)
        return

    rows = []
    for n, q in enumerate(questions, start=1):
        row = evaluate_question(q, args.mode, args.top_k, not args.no_judge)
        rows.append(row)
        status = "decline" if row["kind"] == "decline" else ("ok " if row["correct"] and row["source"] else "FAIL")
        if row["kind"] == "decline":
            status = "ok " if row["declined"] else "FAIL"
        print(f"[{n:2d}/{len(questions)}] {row['id']} {status} {row['seconds']:5.1f}s  {row['hard_case']}", file=sys.stderr)

    summary = metrics.summarise(rows)
    categories = metrics.by_category(rows)
    cross_check = official_cross_check(questions, rows)
    print_report(summary, categories, rows, cross_check)

    label = args.label or f"{args.mode}-k{args.top_k}"
    report = {
        "run": {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "label": label,
            "questions_file": questions_path.as_posix(),
            "mode": args.mode,
            "top_k": args.top_k,
            "chat_model": config.CHAT_MODEL,
            "embed_model": config.EMBED_MODEL,
            "rrf_k": config.RRF_K,
            "chunks": len(retriever.chunks),
            "judge": not args.no_judge,
        },
        "summary": summary,
        "official_cross_check": cross_check,
        "by_category": categories,
        "rows": rows,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M%S}_{questions_path.stem}_{label}"
    out = REPORTS_DIR / f"{stem}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"\nReport saved to {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
