"""Answer every question in a questions file and write a results file.

Usage:
    python run_questions.py <questions.json> <results.json>

The questions file is a JSON list of objects; only "id" and "question" are used:
    [{"id": "H01", "question": "..."}]

The results file is a JSON list with one object per question:
    [{"id": "H01", "question": "...", "answer": "...",
      "sources": [{"doc": "...", "page": 1}], "dont_know": false}]

Score it with the data pack's scorer:
    python data/score.py <questions.json> <results.json>
"""
import json
import sys
import time
from pathlib import Path

from helpdesk.pipeline import ask


def run(questions_path: Path, results_path: Path) -> list[dict]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    results = []
    started = time.time()

    for n, item in enumerate(questions, start=1):
        t0 = time.time()
        result = ask(item["question"])          # always returns answer / sources / dont_know
        results.append({"id": item["id"], "question": item["question"], **result})

        status = "declined" if result["dont_know"] else "answered"
        print(f"[{n}/{len(questions)}] {item['id']} {status} in {time.time() - t0:.1f}s", file=sys.stderr)

        # Save after every question, so an interrupted run keeps what it has done.
        results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    print(f"Done: {len(results)} questions in {time.time() - started:.0f}s -> {results_path}", file=sys.stderr)
    return results


def main() -> None:
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    questions_path, results_path = Path(sys.argv[1]), Path(sys.argv[2])
    if not questions_path.exists():
        sys.exit(f"Questions file not found: {questions_path}")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    run(questions_path, results_path)


if __name__ == "__main__":
    main()
