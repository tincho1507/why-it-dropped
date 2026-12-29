"""The tools the agent can use. None of them takes a file path."""

import json
import re
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

from why_it_dropped.documents import Document

MAX_ROWS = 50
MAX_RESULTS = 5
EXPLANATION_COUNT = 5
EXCERPT_WORDS = 40
QUERY_SECONDS = 10

ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def _authorize(action: int, *_: str | None) -> int:
    """Allow reads only. Read-only mode alone would still let ATTACH open other files."""
    return sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _cell(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return "NULL" if value is None else str(value)


class Tools:
    """Read-only access to the company database and documents."""

    def __init__(self, db_path: Path, documents: dict[str, Document]) -> None:
        self.documents = documents
        self._db = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        self.schema = "\n".join(
            row[0] for row in self._db.execute("SELECT sql FROM sqlite_master WHERE sql NOT NULL")
        )
        self._db.set_authorizer(_authorize)
        # The index lives in its own in-memory database, out of reach of run_sql.
        self._index = sqlite3.connect(":memory:")
        self._index.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, title, body,"
            " tokenize = 'porter unicode61')"
        )
        self._index.executemany(
            "INSERT INTO docs VALUES (?, ?, ?)",
            [(d.id, d.title, d.body) for d in documents.values()],
        )

    def run_sql(self, query: str) -> str:
        """Run one read-only query and return at most 50 rows as text."""
        deadline = time.monotonic() + QUERY_SECONDS
        self._db.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        try:
            cursor = self._db.execute(query)
            rows = cursor.fetchmany(MAX_ROWS + 1)
        except (sqlite3.Error, sqlite3.Warning) as error:
            return f"SQL error: {error}"
        if cursor.description is None:
            return "SQL error: only SELECT queries are allowed"
        lines = [" | ".join(column[0] for column in cursor.description)]
        lines += [" | ".join(_cell(value) for value in row) for row in rows[:MAX_ROWS]]
        if not rows:
            lines.append("(no rows)")
        if len(rows) > MAX_ROWS:
            lines.append(f"(only the first {MAX_ROWS} rows are shown)")
        return "\n".join(lines)

    def search_ids(self, query: str) -> list[tuple[str, str]]:
        """Return the id and excerpt of the best BM25 matches."""
        # Quoting each term keeps codes such as A-200 together and disables FTS5 operators.
        terms = re.findall(r"\w+(?:-\w+)*", query)
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        return self._index.execute(
            f"SELECT id, snippet(docs, 2, '', '', '...', {EXCERPT_WORDS}) FROM docs"
            f" WHERE docs MATCH ? ORDER BY bm25(docs), id LIMIT {MAX_RESULTS}",
            (match,),
        ).fetchall()

    def search_docs(self, query: str) -> str:
        """Search the documents by keywords and return up to 5 results."""
        results = []
        for doc_id, excerpt in self.search_ids(query):
            doc = self.documents[doc_id]
            text = " ".join(excerpt.split())
            results.append(f"{doc.id} | {doc.date} | {doc.type} | {doc.title}\n  {text}")
        return "\n".join(results) or "No documents match."

    def search_explanations(self, arguments: dict) -> tuple[list[tuple[dict, str]], str]:
        """Run one search for each of five explanations.

        Return the arguments and result of every search, and the text for the model, where each
        document appears once. Without five different explanations and queries nothing is searched.
        """
        given = arguments.get("explanations")
        try:
            given = json.loads(given) if isinstance(given, str) else given
            pairs = [(item["explanation"].strip(), item["query"].strip()) for item in given]
        except (ValueError, TypeError, KeyError, AttributeError):
            pairs = []
        different = all(
            len({text.lower() for text in side}) == len(pairs) for side in zip(*pairs, strict=True)
        )
        if len(pairs) != EXPLANATION_COUNT or not different or not all(all(p) for p in pairs):
            return [], (
                f"Bad arguments: give {EXPLANATION_COUNT} different explanations,"
                " each with its own query."
            )
        searches, parts, seen = [], [], set()
        for number, (explanation, query) in enumerate(pairs, start=1):
            result = self.search_docs(query)
            searches.append(({"query": query, "explanation": explanation}, result))
            entries = re.split(r"\n(?=DOC-\d+ \| )", result)
            new = [entry for entry in entries if entry.split(" | ")[0] not in seen]
            seen |= {entry.split(" | ")[0] for entry in entries}
            text = "\n".join(new) or "No documents that are not listed above."
            parts.append(f"{number}. {explanation}\nQuery: {query}\n{text}")
        return searches, "\n\n".join(parts)

    def read_doc(self, id: str) -> str:
        """Return one full document."""
        doc = self.documents.get(id.strip().upper())
        if doc is None:
            return f"Unknown document id: {id}"
        return f"{doc.id} | {doc.date} | {doc.type}\n{doc.title}\n\n{doc.body}"

    def call(self, name: str, arguments: dict) -> str:
        """Run a tool by name. Bad names and arguments come back as text for the model."""
        available: dict[str, Callable[..., str]] = {
            "run_sql": self.run_sql,
            "search_docs": self.search_docs,
            "read_doc": self.read_doc,
        }
        if name not in available:
            return f"Unknown tool: {name}"
        try:
            return available[name](**arguments)
        except (TypeError, AttributeError) as error:
            return f"Bad arguments for {name}: {error}"


def _schema(name: str, description: str, argument: str, meaning: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {argument: {"type": "string", "description": meaning}},
                "required": [argument],
            },
        },
    }


SQL_TOOL = _schema(
    "run_sql",
    f"Run one read-only SQLite query. Returns at most {MAX_ROWS} rows.",
    "query",
    "A SELECT statement",
)
DOCUMENT_TOOLS = [
    _schema(
        "search_docs",
        f"Keyword search over the internal documents. Returns up to {MAX_RESULTS} results with id,"
        " date, type, title and a short excerpt.",
        "query",
        "Keywords",
    ),
    _schema("read_doc", "Return one full document.", "id", "Document id, such as DOC-000"),
]
EXPLANATIONS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_explanations",
        "description": "Search the internal documents for five different explanations at once."
        " Returns the results of each search, without repeated documents."
        f" Works once and counts as {EXPLANATION_COUNT} tool calls.",
        "parameters": {
            "type": "object",
            "properties": {
                "explanations": {
                    "type": "array",
                    "minItems": EXPLANATION_COUNT,
                    "maxItems": EXPLANATION_COUNT,
                    "items": {
                        "type": "object",
                        "properties": {
                            "explanation": {
                                "type": "string",
                                "description": "What may have happened",
                            },
                            "query": {
                                "type": "string",
                                "description": "Words someone at the company would use to tell it",
                            },
                        },
                        "required": ["explanation", "query"],
                    },
                }
            },
            "required": ["explanations"],
        },
    },
}
