"""Documents in: turn every PDF into clean, ordered blocks with metadata.

Each page becomes a list of blocks in reading order. A block is either one
line of text or one whole table (rendered as a markdown table). Every page
also carries its document's metadata: file name, title, type, date and, for
circulars, the subject line.

Why pdfplumber: it finds tables with their position on the page, so we can
cut them out of the running text, keep them whole, and put them back in the
right place between the paragraphs.
"""
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pdfplumber

from helpdesk import config

# Every page has a running header and footer like
#   "Northfield Institute of Technology is a fictional institute made for this course."
#   "Fee and Refund Policy 2026-27 - page 1"
# They carry no content, so lines matching these patterns are dropped.
_BOILERPLATE = [
    re.compile(r"fictional institute made for this course", re.IGNORECASE),
    re.compile(r"-\s*page\s+\d+\s*$", re.IGNORECASE),
]

# Phrases the documents use to state their own date.
_DATE_PATTERNS = [
    re.compile(r"Approved by .*? on (\d{1,2} \w+ \d{4})"),   # regulations
    re.compile(r"Issued on (\d{1,2} \w+ \d{4})"),            # fee policy
    re.compile(r"^Date:\s*(\d{1,2} \w+ \d{4})", re.MULTILINE),  # circulars
]

# Lines inside one paragraph are about 13.4 points apart; a new paragraph,
# clause or item starts after a bigger gap (17+). Anything above this
# threshold is treated as the start of a new paragraph.
PARAGRAPH_GAP = 15.0


@dataclass
class Block:
    """One piece of a page in reading order: a text line or a whole table."""
    kind: str          # "text" or "table"
    text: str          # the line, or the table as markdown
    top: float         # vertical position on the page (used only for ordering)
    new_paragraph: bool = True   # False when the line continues the paragraph above


@dataclass
class Page:
    """One PDF page with the metadata of the document it belongs to."""
    doc: str                       # file name, e.g. "nfit_fee_and_refund_policy_2026-27.pdf"
    page: int                      # PDF page number, starting at 1
    doc_title: str                 # e.g. "Circular No. AC-07/2026"
    doc_type: str                  # "regulations", "policy" or "circular"
    doc_date: str                  # ISO date, e.g. "2026-06-02"
    subject: str = ""              # circulars only: the "Subject:" line
    blocks: list[Block] = field(default_factory=list)

    @property
    def text(self) -> str:
        """The page as plain text, tables included."""
        return "\n".join(block.text for block in self.blocks)


def _clean(line: str) -> str:
    """Collapse runs of spaces (the PDFs put two spaces after clause numbers)."""
    return re.sub(r"\s+", " ", line).strip()


def _is_boilerplate(line: str) -> bool:
    return any(pattern.search(line) for pattern in _BOILERPLATE)


def table_to_markdown(rows: list[list[str | None]]) -> str:
    """Render a table (first row = header) as a markdown table.

    Markdown keeps every row on one line with its column values, so the
    meaning of each cell ("week 3 or week 4" -> "50%") stays readable for
    both the search index and the answer model.
    """
    cleaned = [[_clean(cell or "") for cell in row] for row in rows]
    header, *body = cleaned
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def _inside(word: dict, bbox: tuple) -> bool:
    """True if a word's centre lies inside a table's bounding box."""
    x0, top, x1, bottom = bbox
    cx = (word["x0"] + word["x1"]) / 2
    cy = (word["top"] + word["bottom"]) / 2
    return x0 <= cx <= x1 and top <= cy <= bottom


def _page_blocks(pdf_page) -> list[Block]:
    """Read one page into text-line and table blocks, sorted top to bottom."""
    tables = pdf_page.find_tables()
    bboxes = [table.bbox for table in tables]

    blocks = [
        Block("table", table_to_markdown(table.extract()), table.bbox[1])
        for table in tables
    ]

    # Text outside the tables: filter out characters inside any table box,
    # then read the remaining text line by line.
    outside = pdf_page.filter(
        lambda obj: obj.get("object_type") != "char"
        or not any(_inside(obj, bbox) for bbox in bboxes)
    )
    for line in outside.extract_text_lines():
        text = _clean(line["text"])
        if text and not _is_boilerplate(text):
            blocks.append(Block("text", text, line["top"]))

    blocks.sort(key=lambda block: block.top)

    # Mark which text lines continue the paragraph above them: a small gap to
    # the previous line, and neither line is a table.
    for previous, block in zip(blocks, blocks[1:]):
        if (
            block.kind == "text"
            and previous.kind == "text"
            and block.top - previous.top < PARAGRAPH_GAP
        ):
            block.new_paragraph = False
    return blocks


def _parse_date(text: str) -> str:
    """Find the document's own date and return it as YYYY-MM-DD."""
    for pattern in _DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            return datetime.strptime(match.group(1), "%d %B %Y").date().isoformat()
    raise ValueError("No document date found")


def _doc_type(title: str) -> str:
    lowered = title.lower()
    if lowered.startswith("circular"):
        return "circular"
    if "regulations" in lowered:
        return "regulations"
    return "policy"


def load_pdf(path: Path) -> list[Page]:
    """Load one PDF into Pages that all carry the document's metadata."""
    with pdfplumber.open(path) as pdf:
        page_blocks = [_page_blocks(page) for page in pdf.pages]

    # Document metadata comes from the first page. Its first three lines are
    # the institute name, the issuing office and the document title.
    first_lines = [b.text for b in page_blocks[0] if b.kind == "text"]
    title = first_lines[2]
    first_text = "\n".join(first_lines)
    subject = re.search(r"^Subject:\s*(.+)$", first_text, re.MULTILINE)

    return [
        Page(
            doc=path.name,
            page=number,
            doc_title=title,
            doc_type=_doc_type(title),
            doc_date=_parse_date(first_text),
            subject=subject.group(1) if subject else "",
            blocks=blocks,
        )
        for number, blocks in enumerate(page_blocks, start=1)
    ]


def load_documents(docs_dir: Path = config.DOCS_DIR) -> list[Page]:
    """Load every PDF in the documents folder, sorted by file name."""
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDFs found in {docs_dir}. Unzip the data pack into data/ first."
        )
    return [page for path in pdfs for page in load_pdf(path)]


if __name__ == "__main__":
    # Quick look at what was extracted:  python -m helpdesk.documents
    for page in load_documents():
        print(f"=== {page.doc} | page {page.page} | {page.doc_type} | {page.doc_date} | {page.doc_title}")
        print(page.text, "\n")
