"""Ask the NFIT help desk a question from the terminal.

Usage:
    python ask.py "How much late fee do I pay if I pay 12 days late?"
    python ask.py                      # interactive: keep asking until you type 'exit'
    python ask.py --json "question"    # print the raw {answer, sources, dont_know} object
    python ask.py --debug "question"   # also show the retrieved chunks and the model's working
"""
import argparse
import json
import sys

from helpdesk.pipeline import ask_detailed


def show(question: str, as_json: bool, debug: bool) -> None:
    result = ask_detailed(question)

    if as_json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return

    print()
    print(result.answer)
    print()
    if result.dont_know:
        print("(The help desk declined: this is not something the documents can answer.)")
    for source in result.sources:
        print(f"  Source: {source['doc']}, page {source['page']}")

    if debug:
        print("\n--- retrieved chunks ---")
        for n, hit in enumerate(result.hits, start=1):
            mark = "*" if f"S{n}" in [i.strip().upper() for i in result.cited_ids] else " "
            print(f" {mark}S{n} [{hit.chunk.chunk_id}] p{hit.chunk.page} ({hit.reason}) ranks={hit.ranks}")
        print("\n--- model working ---")
        print(result.working)
    print()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Ask the NFIT student help desk a question.")
    parser.add_argument("question", nargs="*", help="the question (leave empty for interactive mode)")
    parser.add_argument("--json", action="store_true", help="print the raw result object")
    parser.add_argument("--debug", action="store_true", help="show retrieved chunks and model working")
    args = parser.parse_args()

    if args.question:
        show(" ".join(args.question), args.json, args.debug)
        return

    print("NFIT Student Help Desk. Ask about regulations, fees, refunds or exams. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nYour question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            show(question, args.json, args.debug)


if __name__ == "__main__":
    main()
