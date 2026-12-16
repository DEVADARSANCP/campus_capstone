"""Answers: write a grounded reply from the retrieved chunks.

The retrieved chunks are shown to Gemini as numbered sources (S1, S2, ...),
each with its document, date, page and any "replaced by" note. Gemini returns
a structured object (validated with Pydantic) that cites sources by their id.
The ids are then mapped back to file names and pages in code, so a citation
can only ever point to a chunk that was really retrieved: the model cannot
invent a document name or page number.
"""
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from helpdesk import config, llm
from helpdesk.prompts import SYSTEM_PROMPT, USER_TEMPLATE
from helpdesk.retrieval import Hit


class ModelReply(BaseModel):
    """The structure Gemini must return (kept flat: the endpoint handles flat schemas best).

    Field order matters: the model writes the fields in this order, so it
    reasons first (working), then decides whether to decline (dont_know),
    and only then writes the answer, which must agree with that decision.
    """
    working: str = Field(description="Short private notes: which sources apply, which is newer, and any arithmetic.")
    dont_know: bool = Field(description="True when declining: not in the sources, a prediction, or a request to change something.")
    answer: str = Field(description="The reply to the student, in plain words.")
    source_ids: list[str] = Field(description='Ids of the sources used, e.g. ["S1", "S3"].')


@dataclass
class Answer:
    """The final answer plus everything needed to inspect or evaluate it."""
    answer: str
    sources: list[dict]                 # [{"doc": ..., "page": ...}], in citation order
    dont_know: bool
    working: str = ""
    cited_ids: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)

    def to_dict(self) -> dict:
        """The public shape returned by ask()."""
        return {"answer": self.answer, "sources": self.sources, "dont_know": self.dont_know}


def format_sources(hits: list[Hit]) -> str:
    """Render the retrieved chunks as numbered sources for the prompt."""
    blocks = []
    for n, hit in enumerate(hits, start=1):
        c = hit.chunk
        blocks.append(f"[S{n}] {c.header} | file {c.doc}\n{c.text}")
    return "\n\n".join(blocks)


def _sources_for(ids: list[str], hits: list[Hit]) -> list[dict]:
    """Map cited ids ("S2") to {"doc", "page"}, dropping unknown ids and duplicates."""
    sources, seen = [], set()
    for source_id in ids:
        number = source_id.strip().upper().lstrip("S")
        if not number.isdigit() or not 1 <= int(number) <= len(hits):
            continue                                   # an id the model made up: ignore it
        chunk = hits[int(number) - 1].chunk
        key = (chunk.doc, chunk.page)
        if key not in seen:
            seen.add(key)
            sources.append({"doc": chunk.doc, "page": chunk.page})
    return sources


def generate(question: str, hits: list[Hit]) -> Answer:
    """Ask Gemini to answer the question from the retrieved chunks."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(sources=format_sources(hits), question=question)},
    ]
    response = llm.with_retry(
        llm.get_client().chat.completions.parse,
        model=config.CHAT_MODEL,
        messages=messages,
        response_format=ModelReply,
        temperature=config.TEMPERATURE,
    )
    reply = response.choices[0].message.parsed
    if reply is None:                                  # refusal or unparseable output
        return Answer("Sorry, I could not produce an answer to that question.", [], True, hits=hits)

    sources = _sources_for(reply.source_ids, hits)
    # An answer must show where it comes from. If the model answered but cited
    # nothing usable, fall back to the top-ranked chunk it was given.
    if not reply.dont_know and not sources and hits:
        sources = [{"doc": hits[0].chunk.doc, "page": hits[0].chunk.page}]

    return Answer(
        answer=reply.answer.strip(),
        sources=sources,
        dont_know=reply.dont_know,
        working=reply.working,
        cited_ids=reply.source_ids,
        hits=hits,
    )
