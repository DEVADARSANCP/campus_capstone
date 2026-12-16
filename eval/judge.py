"""LLM-as-judge checks with Gemini.

String matching (must_include) checks that the key figure appears, but not
whether the rest of the answer is true. The judge adds three checks:

- grounded: is every factual claim supported by the chunks retrieved for the
  question (cited or not)? A claim that is not grounded is a hallucination.
- faithful: is every claim supported by the chunks the answer actually CITED?
  A claim that is grounded but not faithful is a citation gap: true, but the
  answer does not show where it comes from.
- matches_reference: does the answer agree with the reference answer in the
  test set (same facts and figures, wording may differ)?

The judge sees only the cited chunks, the other retrieved chunks, the answer
and the reference, and returns a structured verdict listing any claim that
fails a check.
"""
from pydantic import BaseModel, Field

from helpdesk import config, llm

JUDGE_PROMPT = """\
You are grading an answer given by a student help desk. Judge strictly and
only from the texts given; do not use outside knowledge.

Definitions: a claim is "supported" by a set of sources if it is stated in
them, or follows from them by simple arithmetic or by comparing their dates.
Saying where a rule comes from, or that an older rule was replaced, counts
as supported if the sources show it.

1. faithful: true if EVERY factual claim in the ANSWER (numbers, dates, rules,
   names, conditions) is supported by the CITED SOURCES alone.
   List claims not supported by the cited sources in unsupported_by_cited.
2. grounded: true if every factual claim is supported by the CITED SOURCES
   together with the OTHER RETRIEVED SOURCES.
   List claims not supported by any source in ungrounded_claims.
3. matches_reference: true if the ANSWER gives the same key facts and figures
   as the REFERENCE ANSWER, and does not contradict it. Extra correct detail
   is fine; different wording is fine.
"""


class Verdict(BaseModel):
    reasoning: str = Field(description="Brief check of each claim against the sources and the reference.")
    unsupported_by_cited: list[str] = Field(description="Claims not supported by the cited sources.")
    ungrounded_claims: list[str] = Field(description="Claims not supported by any source (hallucinations).")
    faithful: bool
    grounded: bool
    matches_reference: bool


def _numbered(texts: list[str]) -> str:
    return "\n\n".join(f"[{n}] {text}" for n, text in enumerate(texts, start=1)) or "(none)"


def judge(question: str, answer: str, cited: list[str], other: list[str], reference: str) -> dict:
    """Return the verdict as a dict (see Verdict for the fields)."""
    content = (
        f"QUESTION:\n{question}\n\n"
        f"CITED SOURCES:\n{_numbered(cited)}\n\n"
        f"OTHER RETRIEVED SOURCES:\n{_numbered(other)}\n\n"
        f"ANSWER:\n{answer}\n\n"
        f"REFERENCE ANSWER:\n{reference}"
    )
    response = llm.with_retry(
        llm.get_client().chat.completions.parse,
        model=config.CHAT_MODEL,
        messages=[{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": content}],
        response_format=Verdict,
        temperature=0.0,
    )
    verdict = response.choices[0].message.parsed
    if verdict is None:
        return {"faithful": None, "grounded": None, "matches_reference": None, "reasoning": "no verdict"}
    return verdict.model_dump()
