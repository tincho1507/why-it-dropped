"""Repeat the searches saved in the stage 2 runs with other ways of ranking the documents.

Needs the optional libraries: uv run --group search python -m why_it_dropped.replay
"""

import csv
import json
import re
import sqlite3
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from statistics import median

from why_it_dropped.documents import Document, load_documents
from why_it_dropped.measure import found_ids

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "runs" / "stage-2b" / "replay.json"
CASES = range(1, 9)
RESULTS = 5
CANDIDATES = 50
RRF_K = 60
EMBEDDER = ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3")
RERANKER = ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473")

Search = Callable[[str], list[str]]


def agent_runs(paths: Iterable[Path], broken_try: int = -1) -> list[dict]:
    """Return one agent run per case and seed, cases 1 to 8.

    The last run that Ollama did not break counts. If it broke them all, `broken_try` picks one.
    """
    tries: dict[tuple[int, int], list[dict]] = {}
    for path in sorted(paths, key=lambda item: item.name):
        for line in path.read_text(encoding="utf-8").splitlines():
            run = json.loads(line)
            if run["system"] == "agent" and run["case_id"] in CASES:
                tries.setdefault((run["case_id"], run["seed"]), []).append(run)
    chosen = []
    for _, runs in sorted(tries.items()):
        whole = [run for run in runs if run["stop_reason"] != "ollama_error"]
        chosen.append(whole[-1] if whole else runs[broken_try])
    return chosen


def full_text(document: Document) -> str:
    """Return what the models read of a document, which is also what BM25 indexes."""
    return f"{document.title}\n\n{document.body}"


def saved_queries(run: dict) -> list[str]:
    """Return the search_docs queries of a run, in order."""
    return [c["arguments"]["query"] for c in run["tool_calls"] if c["tool"] == "search_docs"]


def bm25(documents: Iterable[Document]) -> Search:
    """Return the search of the agent's tool, but with the first 50 results."""
    index = sqlite3.connect(":memory:")
    index.execute(
        "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, title, body,"
        " tokenize = 'porter unicode61')"
    )
    index.executemany(
        "INSERT INTO docs VALUES (?, ?, ?)", [(d.id, d.title, d.body) for d in documents]
    )

    def search(query: str) -> list[str]:
        terms = re.findall(r"\w+(?:-\w+)*", query)
        if not terms:
            return []
        rows = index.execute(
            f"SELECT id FROM docs WHERE docs MATCH ? ORDER BY bm25(docs), id LIMIT {CANDIDATES}",
            (" OR ".join(f'"{term}"' for term in terms),),
        )
        return [row[0] for row in rows]

    return search


def embedding_search(
    documents: dict[str, Document], device: str | None = None
) -> tuple[Search, dict[str, object]]:
    """Return the search by embeddings, with the first 50 results, and where and how it runs."""
    # Imported here because the library is optional and slow to load.
    from sentence_transformers import SentenceTransformer

    ids = sorted(documents)
    embedder = SentenceTransformer(EMBEDDER[0], revision=EMBEDDER[1], device=device)
    start = time.perf_counter()
    vectors = embedder.encode([full_text(documents[doc_id]) for doc_id in ids])
    info = {
        "indexing_seconds": round(time.perf_counter() - start, 2),
        "device": str(embedder.device),
        "dtype": str(embedder.dtype),
    }

    def search(query: str) -> list[str]:
        scores = embedder.similarity(embedder.encode([query], prompt_name="query"), vectors)[0]
        order = sorted(zip(scores.tolist(), ids, strict=True), key=lambda pair: (-pair[0], pair[1]))
        return [doc_id for _, doc_id in order[:CANDIDATES]]

    return search, info


def rrf(rankings: Iterable[Sequence[str]], k: int = RRF_K) -> list[str]:
    """Join rankings with Reciprocal Rank Fusion and return the first 50."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:CANDIDATES]


def best_ranks(rankings: Iterable[Sequence[str]], keys: Iterable[str]) -> dict[str, int | None]:
    """Return the best position of each key document over the searches of a run."""
    rankings = list(rankings)
    return {
        key: min((ranking.index(key) + 1 for ranking in rankings if key in ranking), default=None)
        for key in keys
    }


def has_all(ranks: dict[str, int | None]) -> bool:
    """Tell whether every key document was among the 5 results of some search."""
    return all(rank is not None and rank <= RESULTS for rank in ranks.values())


def compare(base: Sequence[bool], variant: Sequence[bool]) -> dict[str, object]:
    """Apply the decision rule of specs/stage-2b.md to one variant."""
    won = [i for i, (old, new) in enumerate(zip(base, variant, strict=True)) if new and not old]
    lost = [i for i, (old, new) in enumerate(zip(base, variant, strict=True)) if old and not new]
    missing = len(base) - sum(base)
    return {"won": won, "lost": lost, "passes": 2 * len(won) >= missing and len(lost) <= 1}


def _variants(
    documents: dict[str, Document], templates: set[str]
) -> tuple[dict[str, Search], dict]:
    """Load the models, index the documents and return the six searches."""
    # Imported here because the library is optional and slow to load.
    from sentence_transformers import CrossEncoder

    texts = {doc.id: full_text(doc) for doc in documents.values()}
    embeddings, embedder = embedding_search(documents)
    reranker = CrossEncoder(RERANKER[0], revision=RERANKER[1])

    def rerank(query: str, candidates: list[str]) -> list[str]:
        if not candidates:
            return []
        scores = reranker.predict([(query, texts[doc_id]) for doc_id in candidates]).tolist()
        order = sorted(zip(scores, candidates, strict=True), key=lambda pair: (-pair[0], pair[1]))
        return [doc_id for _, doc_id in order]

    full = bm25(documents.values())
    no_templates = bm25(d for d in documents.values() if d.id not in templates)

    def hybrid(query: str) -> list[str]:
        return rrf([full(query), embeddings(query)])

    info = {
        "embedder": embedder,
        "reranker": {"device": str(reranker.device), "dtype": str(reranker.dtype)},
    }
    return {
        "a. BM25": full,
        "b. BM25, no templates": no_templates,
        "c. embeddings": embeddings,
        "d. hybrid": hybrid,
        "e. hybrid, reranked": lambda query: rerank(query, hybrid(query)),
        "f. BM25, reranked": lambda query: rerank(query, full(query)),
    }, info


def _table(runs: list[dict], ranked: dict[str, dict[str, list[str]]], keys: dict) -> dict:
    """Return the ranks, the runs won and lost and the rule for every variant."""
    table, base = {}, None
    for name, results in ranked.items():
        ranks = [
            best_ranks([results[q] for q in saved_queries(run)], keys[run["case_id"]])
            for run in runs
        ]
        found = [has_all(item) for item in ranks]
        base = base or found
        verdict = compare(base, found)
        label = [f"{run['case_id']}/{run['seed']}" for run in runs]
        table[name] = {
            "found": sum(found),
            "by_case": {
                case: sum(ok for ok, run in zip(found, runs, strict=True) if run["case_id"] == case)
                for case in CASES
            },
            "won": [label[i] for i in verdict["won"]],
            "lost": [label[i] for i in verdict["lost"]],
            "passes": verdict["passes"],
            "ranks": dict(zip(label, ranks, strict=True)),
        }
    return table


def main() -> None:
    """Replay every search, save the rankings and print the table and the decision."""
    paths = list((ROOT / "runs").glob("20261229-0[23]*-agent-*.jsonl"))
    main_runs, other_runs = agent_runs(paths), agent_runs(paths, broken_try=0)
    cases = json.loads((ROOT / "answers" / "cases.json").read_text())["cases"]
    keys = {case["id"]: case["key_docs"] for case in cases}
    with (ROOT / "answers" / "calendar.csv").open(encoding="utf-8") as file:
        templates = {row["id"] for row in csv.DictReader(file) if row["template"]}
    searches, info = _variants(load_documents(), templates)

    in_order = [query for run in main_runs for query in saved_queries(run)]
    everything = dict.fromkeys([*in_order, *(q for run in other_runs for q in saved_queries(run))])
    ranked: dict[str, dict[str, list[str]]] = {}
    seconds: dict[str, list[float]] = {}
    for name, search in searches.items():
        for query in in_order[:3]:
            search(query)  # Warm up.
        ranked[name], seconds[name] = {}, []
        for query in everything:
            start = time.perf_counter()
            ranked[name][query] = search(query)
            seconds[name].append(time.perf_counter() - start)

    for run in main_runs + other_runs:
        again = {d for q in saved_queries(run) for d in ranked["a. BM25"][q][:RESULTS]}
        if again != found_ids(run):
            raise SystemExit("BM25 does not repeat the saved results")

    table = _table(main_runs, ranked, keys)
    for name, row in table.items():
        ordered = sorted(seconds[name])
        row["median_ms"] = round(median(ordered) * 1000, 1)
        row["p95_ms"] = round(ordered[int(0.95 * (len(ordered) - 1))] * 1000, 1)
    record = {
        "searches": len(in_order),
        "distinct_queries": len(everything),
        "templates_removed": len(templates),
        **info,
        "main": table,
        "with_first_try_of_cut_runs": _table(other_runs, ranked, keys),
        "rankings": ranked,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{len(in_order)} searches of {len(main_runs)} runs; {info}")
    for title in ("main", "with_first_try_of_cut_runs"):
        print(f"\n== {title}")
        for name, row in record[title].items():
            print(f"{name:<22} {row['found']:>2}/24 {list(row['by_case'].values())}", end=" ")
            print(f"won {row['won']} lost {row['lost']} passes {row['passes']}", end=" ")
            print(f"{row.get('median_ms', '')} ms, p95 {row.get('p95_ms', '')}")
    go = any(row["passes"] for name, row in table.items() if not name.startswith("a."))
    print(f"\nrule: {'go on with the 40 cases' if go else 'stop before writing cases'}")
    print(OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
