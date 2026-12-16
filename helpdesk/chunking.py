"""Chunking: split the documents into clause-sized pieces for search.

The chunk boundaries follow the documents' own structure, not a fixed size:

- regulations / policy: one chunk per clause ("4.3 To pass a theory course ...")
- circulars: one chunk per numbered item ("2. Condonation (replaces clause 3.3) ...")
- tables: one chunk per table, together with the sentences that introduce or
  explain it, so a table is never split across chunks
- preamble: one chunk per document with its title, date, subject and scope
- closing: the circulars' closing notes (e.g. which clauses stay in force)

Each chunk keeps its document, page and date. Circular items also record which
regulation clauses they replace, and the replaced regulation clauses record
which circular replaced them, so the answer step can let the newer document win.
"""
import json
import re
from dataclasses import asdict, dataclass, field

from helpdesk import config
from helpdesk.documents import Block, Page, load_documents

# "3. Attendance", "1. Fees for each semester (B.Tech)": a section heading,
# i.e. one short line that does not end in a full stop like a sentence would
_HEADING = re.compile(r"^(\d{1,2})\.\s+([A-Z].{0,80}[^.])$")
# "4.3 To pass a theory course ...": a clause
_CLAUSE = re.compile(r"^(\d{1,2}\.\d{1,2})\s+\S")
# "2. Condonation (replaces clause 3.3). ...": a numbered circular item
_ITEM = re.compile(r"^(\d{1,2})\.\s+\S")
# "(replaces clause 3.1)", "replaces clauses 7.2 and 7.3", "replaces the first sentence of clause 3.5"
_REPLACES = re.compile(r"replaces (?:the [\w\s]+? of )?clauses? ([\d.]+(?:(?:,\s*|\s+and\s+)[\d.]+)*)")
# "In part, see section 3": a pointer to another section of the same document
_SEE_SECTION = re.compile(r"\bsee section (\d{1,2})\b", re.IGNORECASE)


@dataclass
class Chunk:
    chunk_id: str               # e.g. "nfit_academic_regulations_r2024#4.3"
    doc: str                    # PDF file name (used in citations)
    page: int                   # PDF page number, starting at 1
    doc_title: str
    doc_type: str               # "regulations", "policy" or "circular"
    doc_date: str               # ISO date of the document
    kind: str                   # "clause", "item", "table", "preamble", "closing" or "text"
    section: str                # e.g. "3. Attendance" ("" for circulars)
    clause: str                 # "4.3" for clauses, "item 2" for circular items, "" otherwise
    text: str                   # the chunk's own text
    replaces: list[str] = field(default_factory=list)       # circular items: clauses replaced
    superseded_by: list[str] = field(default_factory=list)  # regulation clauses: replacing circulars
    refers_to: list[str] = field(default_factory=list)      # section numbers it points to ("see section 3")

    @property
    def section_number(self) -> str:
        """"3" for section "3. Tuition fee refund ...", "" when there is no section."""
        return self.section.split(".", 1)[0] if self.section else ""

    @property
    def header(self) -> str:
        """Context line shown above the chunk text, to the search index and the model."""
        parts = [f"{self.doc_title} (dated {self.doc_date}), page {self.page}"]
        if self.section:
            parts.append(f"Section {self.section}")
        if self.replaces:
            parts.append("Replaces R2024 clause " + ", ".join(self.replaces))
        if self.superseded_by:
            parts.append("Replaced by " + "; ".join(self.superseded_by))
        return " | ".join(parts)

    @property
    def embedding_text(self) -> str:
        """The text that is embedded and keyword-indexed: header + content."""
        return f"{self.header}\n{self.text}"


@dataclass
class _Paragraph:
    """Lines joined back into one paragraph, or one whole table."""
    kind: str      # "text" or "table"
    text: str
    page: int


def _paragraphs(pages: list[Page]) -> list[_Paragraph]:
    """Join continuation lines into paragraphs, across all pages of one document."""
    paragraphs: list[_Paragraph] = []
    for page in pages:
        for block in page.blocks:
            if block.kind == "text" and not block.new_paragraph and paragraphs:
                paragraphs[-1].text += " " + block.text
            else:
                paragraphs.append(_Paragraph(block.kind, block.text, page.page))
    return paragraphs


def _doc_stem(doc: str) -> str:
    return doc.rsplit(".", 1)[0]


def _chunk_document(pages: list[Page]) -> list[Chunk]:
    """Split one document (all its pages) into chunks."""
    first = pages[0]
    stem = _doc_stem(first.doc)
    is_circular = first.doc_type == "circular"

    def new_chunk(kind: str, paragraph: _Paragraph, section: str = "", clause: str = "") -> Chunk:
        return Chunk(
            chunk_id="", doc=first.doc, page=paragraph.page, doc_title=first.doc_title,
            doc_type=first.doc_type, doc_date=first.doc_date, kind=kind,
            section=section, clause=clause, text=paragraph.text,
        )

    chunks: list[Chunk] = []
    section = ""          # current section heading, e.g. "3. Attendance"
    started = False       # False while still in the preamble

    for paragraph in _paragraphs(pages):
        current = chunks[-1] if chunks else None
        text = paragraph.text

        # 1. Tables: one chunk each. Intro text just before the table (same
        #    section, no clause yet) is pulled into the table chunk.
        if paragraph.kind == "table":
            if current and current.kind == "text" and current.section == section:
                current.kind = "table"
                current.text += "\n" + text
            else:
                chunks.append(new_chunk("table", paragraph, section))
            started = True
            continue

        # 2. Circulars: numbered items; anything after the items is the closing.
        if is_circular:
            item = _ITEM.match(text)
            if item:
                chunk = new_chunk("item", paragraph, clause=f"item {item.group(1)}")
                replaced = _REPLACES.search(text)
                if replaced:
                    chunk.replaces = re.findall(r"\d+\.\d+", replaced.group(1))
                chunks.append(chunk)
                started = True
            elif not started:
                _add_to_preamble(chunks, new_chunk, paragraph)
            elif current.kind == "closing":
                current.text += "\n" + text
            else:
                chunks.append(new_chunk("closing", paragraph))
            continue

        # 3. Regulations / policy: section headings, clauses and loose text.
        heading = _HEADING.match(text)
        clause = _CLAUSE.match(text)
        if heading:
            section = text
            started = True
        elif clause and clause.group(1).split(".")[0] == section.split(".")[0]:
            chunks.append(new_chunk("clause", paragraph, section, clause.group(1)))
        elif not started:
            _add_to_preamble(chunks, new_chunk, paragraph)
        elif current and current.section == section and current.kind in ("table", "text"):
            current.text += "\n" + text          # e.g. a note right after a table
        else:
            chunks.append(new_chunk("text", paragraph, section))

    # Cross-references inside the document, e.g. the fee table's "see section 3".
    for chunk in chunks:
        chunk.refers_to = sorted(set(_SEE_SECTION.findall(chunk.text)))

    # Stable, readable ids: "<doc>#4.3", "<doc>#item-2", "<doc>#table-1", ...
    counters: dict[str, int] = {}
    for chunk in chunks:
        if chunk.clause:
            chunk.chunk_id = f"{stem}#{chunk.clause.replace(' ', '-')}"
        else:
            counters[chunk.kind] = counters.get(chunk.kind, 0) + 1
            chunk.chunk_id = f"{stem}#{chunk.kind}-{counters[chunk.kind]}"
    return chunks


def _add_to_preamble(chunks: list[Chunk], new_chunk, paragraph: _Paragraph) -> None:
    """Collect everything before the first section/item into one preamble chunk."""
    if chunks and chunks[-1].kind == "preamble":
        chunks[-1].text += "\n" + paragraph.text
    else:
        chunks.append(new_chunk("preamble", paragraph))


def _link_supersessions(chunks: list[Chunk]) -> None:
    """Mark each regulation clause with the circular items that replace it.

    The circulars state which R2024 clauses they replace ("replaces clause
    3.1"); this copies that link onto the regulation clause itself, so a
    search hit on the old clause also tells the model a newer rule exists.
    """
    for item in (c for c in chunks if c.replaces):
        for old in chunks:
            if old.doc_type == "regulations" and old.clause in item.replaces:
                old.superseded_by.append(f"{item.doc_title} {item.clause} ({item.doc_date})")


def build_chunks(pages: list[Page] | None = None) -> list[Chunk]:
    """Load all documents (unless pages are given) and chunk them."""
    pages = pages if pages is not None else load_documents()
    by_doc: dict[str, list[Page]] = {}
    for page in pages:
        by_doc.setdefault(page.doc, []).append(page)

    chunks = [chunk for doc_pages in by_doc.values() for chunk in _chunk_document(doc_pages)]
    _link_supersessions(chunks)
    return chunks


def save_chunks(chunks: list[Chunk], path=config.CACHE_DIR / "chunks.json") -> None:
    """Write the chunks to a JSON file for inspection and debugging."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    # Inspect the chunks:  python -m helpdesk.chunking
    all_chunks = build_chunks()
    save_chunks(all_chunks)
    for c in all_chunks:
        print(f"[{c.chunk_id}] p{c.page} {c.kind} ({len(c.text)} chars)")
        print("   ", c.header)
        print("   ", c.text[:110].replace("\n", " / "), "\n")
    print(f"{len(all_chunks)} chunks written to {config.CACHE_DIR / 'chunks.json'}")
