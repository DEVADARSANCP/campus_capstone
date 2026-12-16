"""The help desk pipeline: ask(question) -> {"answer", "sources", "dont_know"}.

    question -> search (helpdesk.retrieval) -> answer (helpdesk.answer) -> result

Every question goes through ask(). It always returns the same shape, even
when something goes wrong, so a batch run never stops halfway.
"""
from helpdesk import config
from helpdesk.answer import Answer, generate
from helpdesk.retrieval import get_retriever


def ask_detailed(question: str, top_k: int = config.TOP_K, mode: str = "hybrid") -> Answer:
    """Answer a question and keep the retrieved chunks and the model's notes.

    Used by the evaluation, which needs to look inside each step. top_k and
    mode ("hybrid", "dense" or "bm25") let experiments change the search.
    """
    question = (question or "").strip()
    if not question:
        return Answer("Please type a question about NFIT rules, fees or exams.", [], True)

    hits = get_retriever().search(question, top_k=top_k, mode=mode)
    return generate(question, hits)


def ask(question: str) -> dict:
    """Answer one student question from the NFIT documents.

    Returns {"answer": str, "sources": [{"doc": str, "page": int}], "dont_know": bool}.
    """
    try:
        return ask_detailed(question).to_dict()
    except Exception as error:  # noqa: BLE001 - ask() must always return its shape
        return {
            "answer": f"Sorry, the help desk could not answer right now ({type(error).__name__}).",
            "sources": [],
            "dont_know": True,
        }
