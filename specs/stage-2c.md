# Stage 2C: two better searches, with the agent working

Status: written before the code.

## Goal

The replay of stage 2B only told what other rankings return for queries written with BM25. This is
the last test of the comparison: the agent itself works with a better search, on the same 10 cases
and 500 documents. No new cases are written.

Frozen: the documents, the database, the answer key, the grader, the limits (15 tool calls,
6 minutes, 32,768 tokens of context, 3 citations), the model and its sampling settings.

## Reference

The agent with BM25, from the runs of stage 2. The four runs that Ollama cut are replaced:

| Run | Replacement |
| --- | --- |
| Case 5, seeds 1 to 3 | `runs/stage-2b/case-5-fresh-load.jsonl`, the first full runs of 2026-12-29 |
| Case 2, seed 3 | One new run with the same agent, recorded in `runs/stage-2c/reference.jsonl` |

Both figures are reported: the corrected reference and the original one, where a cut run counts as
not solved. The rule uses the corrected one.

## Variants

| | Search | Method |
| --- | --- | --- |
| A | Hybrid: variant d of `specs/stage-2b.md`, unchanged | The same agent, prompt and tool descriptions |
| B | The same hybrid | A plus one step, `search_explanations` |

There is no reranker: one more run is not enough to tell it from chance.

**Results of the hybrid search.** They look like those of BM25: id, date, type, title and excerpt.
The excerpt is the one BM25 gives for that document. If the document shares no word with the query,
the excerpt is its first 40 words.

**The new step of B.** After confirming the symptom with SQL, the model calls `search_explanations`
with five different explanations and a query for each, in the words someone at the company would
use to tell it. The program runs the five searches and returns the results grouped by explanation.
A document already listed is not repeated. Then the agent goes on as usual.

- The five searches count as 5 of the 15 calls. If fewer than 5 are left, the case ends at the
  limit, as with any call too many.
- It works once, and only after some `run_sql` call. Before it, `search_docs` and `read_doc` answer
  that the explanations come first. A call refused for any of this, or without five different
  explanations and queries, counts as one call.
- The instruction is general. It names no case, document, customer, product, place or cause, and it
  gives no examples.

The record keeps one entry per search, so that the key documents are counted as in stage 2.

## Embeddings on the CPU

Qwen4 needs the whole GPU, so the embeddings run on the CPU. Before the runs, two things are
checked:

1. The speed of Qwen4, reading and writing, changes by at most 10% with the embeddings loaded and
   in use. The same requests are timed with and without them, in alternation.
2. The first 5 results are compared with those saved in stage 2B, which came from the GPU. The
   differences are reported.

**Outcome, before any run.** The speed of Qwen4 changes by -2.3% reading and +0.3% writing, and a
query takes 0.05 s (`runs/stage-2c/speed.json`). The CPU rounds differently from the GPU: 15 of the
146 saved queries return some other document (`runs/stage-2c/cpu-results.json`). With the GPU none
does. Other precisions and document vectors made on the GPU were also compared, only by how many
queries match the saved ones: from 12 to 18 differ. The defaults of the library stay.

## Runs

1. Everything is frozen in one commit.
2. One check of each variant: case 1, seed 99. It only shows that the code works and does not count.
3. The new run of the reference.
4. 60 runs: A and B on the 10 cases with seeds 1, 2 and 3, one after the other for each case and
   seed. Which one goes first alternates too.

If Ollama cuts a run, its log is saved in `runs/stage-2c/`, the model is loaded again and the run is
repeated, up to 2 times. If it is cut again, it counts as not solved. Every try is recorded.

## Rule

A variant passes if both hold:

1. On cases 1 to 8 it solves at least 4 more runs of 24 than the corrected reference.
2. On cases 9 and 10 it is right in at least 5 of 6 runs.

| Result | Action |
| --- | --- |
| Some variant passes | Talk again about new cases |
| None passes | Close the comparison of techniques |

## Report

Results by case and run, key documents found, seconds, tokens, tool calls and the type of each
failure, with the types of stage 2 plus `cut` for the runs that Ollama broke. For case 6, the five
explanations and queries of each seed. No setting is changed after seeing results.

## Results

No variant passes. **Decision: the comparison of techniques is closed.**

| | Reference, original | Reference, corrected | A. Hybrid | B. Hybrid and explanations |
| --- | --- | --- | --- | --- |
| Cases 1 to 8, solved of 24 | 13 | 16 | 16 | 15 |
| Needed to pass | | | 20 | 20 |
| Cases 9 and 10, right of 6 | 6 | 6 | 4 | 3 |
| Runs with both key documents, of 24 | | 14 | 11 | 12 |
| Average seconds | | 130 | 169 | 136 |
| Average tokens, read / written | | 49,411 / 3,362 | 48,193 / 3,165 | 40,230 / 2,788 |
| Average tool calls | | 13.8 | 13.6 | 13.8 |
| Failures | | 8 search | 8 search, 2 limit | 9 search, 3 reasoning |

Solved runs of 3, by case:

| Case | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference, corrected | 3 | 2 | 3 | 2 | 2 | 0 | 1 | 3 | 3 | 3 |
| A | 1 | 2 | 3 | 1 | 3 | 2 | 1 | 3 | 2 | 2 |
| B | 1 | 1 | 3 | 3 | 3 | 2 | 0 | 2 | 2 | 1 |

- Ollama cut none of the 61 runs, so nothing was repeated.
- The new run of case 2, seed 3, was solved. With cases 5/1 and 5/2 it takes the reference from 13
  to 16.
- Six runs ended at the limit of calls: A in 4/1, 6/2, 9/1 and 10/3, and B in 6/3 and 8/3. Those of
  4/1, 6/2, 6/3 and 8/3 count as search failures because a key document was missing.
- In B 6/3 and 8/3 the model asked for the explanations with 4 and 3 calls left. The five searches
  did not fit and never ran.

Runs are written as case/seed. The records are in `runs/stage-2c/`.
