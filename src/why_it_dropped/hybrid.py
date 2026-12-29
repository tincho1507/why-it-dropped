"""The agent's tools with a hybrid search: BM25 and embeddings, joined with RRF."""

import re
from pathlib import Path

from why_it_dropped.documents import Document
from why_it_dropped.replay import Search, bm25, embedding_search, rrf
from why_it_dropped.tools import EXCERPT_WORDS, MAX_RESULTS, Tools


class HybridTools(Tools):
    """The same tools and the same format. Only the choice of the 5 documents changes."""

    def __init__(
        self, db_path: Path, documents: dict[str, Document], embeddings: Search | None = None
    ) -> None:
        super().__init__(db_path, documents)
        self._bm25 = bm25(documents.values())
        # On the CPU, because the model of the agent fills the GPU.
        self._embeddings = embeddings or embedding_search(documents, device="cpu")[0]

    def search_ids(self, query: str) -> list[tuple[str, str]]:
        """Return the id and excerpt of the best results of the hybrid search."""
        found = rrf([self._bm25(query), self._embeddings(query)])[:MAX_RESULTS]
        return [(doc_id, self._excerpt(doc_id, query)) for doc_id in found]

    def _excerpt(self, doc_id: str, query: str) -> str:
        """Return the excerpt BM25 would show, or the start if no word of the query is there."""
        terms = re.findall(r"\w+(?:-\w+)*", query)
        if terms:
            row = self._index.execute(
                f"SELECT snippet(docs, 2, '', '', '...', {EXCERPT_WORDS}) FROM docs"
                " WHERE docs MATCH ? AND id = ?",
                (" OR ".join(f'"{term}"' for term in terms), doc_id),
            ).fetchone()
            if row:
                return row[0]
        words = self.documents[doc_id].body.split()
        return " ".join(words[:EXCERPT_WORDS]) + ("..." if len(words) > EXCERPT_WORDS else "")
