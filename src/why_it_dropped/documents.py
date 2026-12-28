"""Load the Markdown documents of the simulated company."""

from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "documents"


@dataclass(frozen=True)
class Document:
    """One company document with its header fields."""

    id: str
    date: str
    type: str
    title: str
    body: str


def load_documents(folder: Path = DOCS_DIR) -> dict[str, Document]:
    """Read every document in the folder, keyed by id."""
    documents = {}
    for path in sorted(folder.glob("DOC-*.md")):
        _, header, body = path.read_text(encoding="utf-8").split("---\n", 2)
        fields = dict(line.split(": ", 1) for line in header.strip().splitlines())
        documents[fields["id"]] = Document(body=body.strip(), **fields)
    return documents
