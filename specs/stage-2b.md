# Stage 2B, first test: replay the saved searches

Status: written before any variant was measured.

## Goal

Find out whether another way of ranking the 500 documents would have shown the agent the key
documents that BM25 did not. It decides whether writing 40 cases is worth it.

Nothing new is written and nothing is connected to the agent. The documents, the database, the
answer key and the agent stay as they were in stage 2.

## Queries

Every `search_docs` call of the 24 agent runs of stage 2 on cases 1 to 8, seeds 1 to 3, word for
word and in the order of the run. Runs that were cut off count with the searches they made.

Some cases were tried more than once because Ollama broke. One run counts for each case and seed:

1. The one that `measure.py` counts, which is the last one that Ollama did not break.
2. If Ollama broke them all, the last one recorded. This applies to case 5 with the three seeds
   and to case 2 with seed 3.

The result is also computed with the first recorded try of those cut runs. It is reported next to
the main one and does not take part in the decision.

## Variants

All return 5 documents and see the same text of each document: its title and its body.

| | Variant | Detail |
| --- | --- | --- |
| a | BM25 | The index and the query of `search_docs`. Must return exactly what the runs saved |
| b | BM25 without template reports | The same, over an index without the 100 documents that have a `template` in `answers/calendar.csv` |
| c | Embeddings | Qwen3-Embedding-0.6B, the stored `query` prompt for queries, none for documents, cosine |
| d | Hybrid | The first 50 of a and the first 50 of c, joined with RRF, k = 60 |
| e | Hybrid, reranked | The first 50 of d, reordered by Qwen3-Reranker-0.6B with its stored prompt |
| f | BM25, reranked | The first 50 of a, reordered by the same reranker |

Ties are broken by document id. Settings are the documented defaults and are not tuned after
seeing results: the prompts, precision and batch size come from the models and from
sentence-transformers, and k = 60 is the value of the paper that introduced RRF.

| Piece | Version |
| --- | --- |
| sentence-transformers | 6.3.0 |
| transformers | 5.27.1 |
| torch | 2.16.0 |
| Qwen/Qwen3-Embedding-0.6B | 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 |
| Qwen/Qwen3-Reranker-0.6B | e61197ed45024b0ed8a2d74b80b4d909f1255473 |

## Measures

- **Main**: in how many of the 24 runs both key documents appear in the 5 results of some search.
- The same for each case.
- Runs that each variant wins and loses against a. A run is won if a lacked a key document and the
  variant shows both, and lost if it is the other way round.
- Position of each key document: the best one over the searches of the run, among the first 50.
- Seconds per search, one query at a time, on the GPU, with Ollama unloaded and the models already
  warm. Indexing the documents is reported apart.

## Decision

| Result | Action |
| --- | --- |
| Some variant from b to f wins at least half of the runs where a lacks a key document, and loses at most one that a had | Go on with the 40 cases |
| None does | Stop before writing cases |

## Limits of this test

The agent wrote these queries while it was reading BM25 results, and its tool told it to use
keywords. With another search it would have read other documents and written other queries. The
test says what each variant returns for these queries, not how many cases the agent would solve.
