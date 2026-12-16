"""Search: find the chunks that answer a question.

Three ways of ranking the chunks, combined:

1. Dense (meaning) search: cosine similarity between the question's Gemini
   embedding and each chunk's embedding. Finds paraphrases such as
   "withdraw in week 3" -> the refund table.
2. BM25 (keyword) search: scores exact word overlap. The tokenizer keeps
   dotted numbers like "9.3" as one token and turns "1,25,000" into
   "125000", so clause numbers and amounts match exactly.
3. Clause lookup: when the question names a clause ("clause 4.3",
   "section 9.3", "what does 9.3 say"), the chunk with that clause number,
   and any circular item that replaces it, is put first.

Dense and BM25 rankings are merged with Reciprocal Rank Fusion (RRF):
score = sum over rankings of 1 / (RRF_K + rank). A chunk that both methods
rank highly wins, and neither method's raw scores need to be comparable.

Finally, two kinds of linked chunk are added to the results:
- cross-references: a chunk that says "see section N" is added when a chunk
  of section N is retrieved (e.g. the fee table, for refund questions);
- newer rules: if a regulation clause in the results has been replaced by a
  circular, the replacing circular item is added, so the answer step always
  sees the newer rule next to the old one.
"""
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from helpdesk import config
from helpdesk.chunking import Chunk, build_chunks
from helpdesk.embeddings import EmbeddingStore

# Common words that carry no meaning for search.
_STOPWORDS = set(
    "a an and are as at be by can do does for from get how i if in is it its me my "
    "of on or so that the this to was what when where which who will with you your".split()
)

# A clause number named in a question: "clause 4.3", "clauses 7.2", "section 9.3",
# "rule 3.1", or "what does 9.3 say".
_CLAUSE_REF = re.compile(
    r"\b(?:clauses?|section|rule|regulation)\s+(\d{1,2}\.\d{1,2})\b"
    r"|\bdoes\s+(\d{1,2}\.\d{1,2})\s+(?:say|state|mean|cover)",
    re.IGNORECASE,
)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens that keep clause numbers and amounts intact.

    "Clause 9.3"  -> ["clause", "9.3"]       (not "9" and "3")
    "Rs 1,25,000" -> ["rs", "125000"]        (Indian digit grouping removed)
    "AC-07/2026"  -> ["ac-07", "2026"]
    """
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())          # 1,25,000 -> 125000
    tokens = re.findall(r"\d+(?:\.\d+)+|[a-z0-9]+(?:[-'][a-z0-9]+)*", text)
    return [t for t in tokens if t not in _STOPWORDS]


@dataclass
class Hit:
    """One retrieved chunk with the evidence for why it was retrieved."""
    chunk: Chunk
    score: float                                   # fused RRF score (higher is better)
    ranks: dict[str, int] = field(default_factory=dict)   # rank per method, 1 = best
    reason: str = "search"                         # "search", "clause lookup" or "newer rule"


class Retriever:
    """Holds the chunk index (embeddings + BM25) and answers search queries."""

    def __init__(self, chunks: list[Chunk] | None = None, store: EmbeddingStore | None = None):
        self.chunks = chunks if chunks is not None else build_chunks()
        self.store = store or EmbeddingStore()
        texts = [c.embedding_text for c in self.chunks]
        self.vectors = self.store.embed(texts)                    # (n_chunks, dims)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    # --- the individual rankings ---------------------------------------------

    def dense_ranking(self, question: str) -> list[int]:
        """Chunk indexes ordered by cosine similarity to the question."""
        query = self.store.embed([question])[0]
        return list(np.argsort(-(self.vectors @ query)))

    def bm25_ranking(self, question: str) -> list[int]:
        """Chunk indexes ordered by BM25 keyword score (chunks with score 0 left out)."""
        scores = self.bm25.get_scores(tokenize(question))
        return [i for i in np.argsort(-scores) if scores[i] > 0]

    def clause_lookup(self, question: str) -> list[int]:
        """Chunks whose clause number the question names, plus circular items replacing it."""
        named = {a or b for a, b in _CLAUSE_REF.findall(question)}
        return [
            i for i, c in enumerate(self.chunks)
            if c.clause in named or named.intersection(c.replaces)
        ]

    # --- the combined search -------------------------------------------------

    def search(self, question: str, top_k: int = config.TOP_K, mode: str = "hybrid") -> list[Hit]:
        """Return the top_k chunks for a question.

        mode: "hybrid" (dense + BM25 + clause lookup, the default),
              "dense" or "bm25" (one method alone, used in experiments).
        """
        rankings: dict[str, list[int]] = {}
        if mode in ("hybrid", "dense"):
            rankings["dense"] = self.dense_ranking(question)
        if mode in ("hybrid", "bm25"):
            rankings["bm25"] = self.bm25_ranking(question)

        # Reciprocal Rank Fusion
        scores: dict[int, float] = {}
        ranks: dict[int, dict[str, int]] = {}
        for method, order in rankings.items():
            for rank, index in enumerate(order, start=1):
                scores[index] = scores.get(index, 0.0) + 1.0 / (config.RRF_K + rank)
                ranks.setdefault(index, {})[method] = rank

        ordered = sorted(scores, key=scores.get, reverse=True)
        hits = [Hit(self.chunks[i], scores[i], ranks[i]) for i in ordered]

        # Clause lookup: named clauses go first, ahead of the fused results.
        if mode == "hybrid":
            pinned = self.clause_lookup(question)
            pinned_hits = [Hit(self.chunks[i], scores.get(i, 0.0), ranks.get(i, {}), "clause lookup")
                           for i in pinned]
            hits = pinned_hits + [h for h in hits if h.chunk.chunk_id not in {p.chunk.chunk_id for p in pinned_hits}]

        hits = hits[:top_k]
        if config.FOLLOW_CROSS_REFERENCES:
            hits = self._add_cross_references(hits)
        return self._add_newer_rules(hits)

    def _add_cross_references(self, hits: list[Hit]) -> list[Hit]:
        """Add chunks that point to a retrieved chunk's section ("see section 3").

        Example: the refund table (section 3) gives a percentage; the fee
        table row "Tuition fee | Rs 1,25,000 | In part, see section 3" holds
        the amount it applies to. When section 3 is retrieved, the fee table
        comes with it, so the model can turn "50%" into a rupee amount.
        """
        present = {h.chunk.chunk_id for h in hits}
        extra = []
        for hit in hits:
            number = hit.chunk.section_number
            if not number:
                continue
            for c in self.chunks:
                if c.doc == hit.chunk.doc and number in c.refers_to and c.chunk_id not in present:
                    extra.append(Hit(c, 0.0, {}, "cross-reference"))
                    present.add(c.chunk_id)
        return hits + extra

    def _add_newer_rules(self, hits: list[Hit]) -> list[Hit]:
        """If an old regulation clause is in the results, add the circular item that replaced it."""
        present = {h.chunk.chunk_id for h in hits}
        extra = []
        for hit in hits:
            if not hit.chunk.superseded_by:
                continue
            for c in self.chunks:
                if hit.chunk.clause in c.replaces and c.chunk_id not in present:
                    extra.append(Hit(c, 0.0, {}, "newer rule"))
                    present.add(c.chunk_id)
        return hits + extra


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Build the index once per process and reuse it."""
    return Retriever()


if __name__ == "__main__":
    # Try a search:  python -m helpdesk.retrieval "what does clause 4.3 say?"
    import sys

    question = " ".join(sys.argv[1:]) or "How much tuition fee do I get back if I withdraw in week 3?"
    print(f"Q: {question}\n")
    for n, hit in enumerate(get_retriever().search(question), start=1):
        c = hit.chunk
        print(f"{n}. [{c.chunk_id}] p{c.page}  score={hit.score:.4f}  ranks={hit.ranks}  ({hit.reason})")
        print(f"   {c.text[:120].replace(chr(10), ' / ')}")
