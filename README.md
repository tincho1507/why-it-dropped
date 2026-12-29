# Why it dropped

An agent that investigates why something happened at a company. It checks the numbers with SQL, looks
for the explanation in internal documents, and answers with the cause, the evidence and what it ruled
out. It runs on your own computer, with an open model.

The company, Calder Supply, is made up, and so are its 500 documents. We planted the cause of each
case, so code can check the answers.

![The page with a recorded investigation: the question, the cause and three documents as evidence](assets/page.png)

In this example, sales of a blender fell in the north. The database shows that stock ran out. One
document says that supplier account 4471 was paused over an unpaid invoice, without naming the
product. Another one, the supply agreement, ties that account to the blender. The agent has to find
both and join them.

## Try the demo

The demo shows four recorded investigations: two solved, one where the evidence is not enough, and one
where the agent is wrong. It needs neither a model nor a graphics card.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Run:

```bash
git clone https://github.com/tincho1507/why-it-dropped.git
cd why-it-dropped
uv run demo
```

3. Open http://127.0.0.1:8501 if the browser does not open by itself. Ctrl+C stops it.

## Run it in full

You also need [Ollama](https://ollama.com/download) and the model, a 36 GB download. It was tested on
one computer, with a 12 GB graphics card and 22 GB of memory for Linux, where an investigation takes
about two minutes.

```bash
ollama pull qwen4:35b-a3b-q4_K_M
uv run app
```

You can ask in English or Spanish, ask follow-up questions about a finished investigation, and approve
or reject each report. The same agent answers in the terminal:

```bash
uv run ask "Why did sales of the E-420 fall in May 2026?"
```

## How it works

```mermaid
flowchart LR
    Q[Question] --> A[Agent<br>Qwen4 on Ollama]
    A <-->|run_sql| D[(SQLite<br>what happened)]
    A <-->|search_docs, read_doc| T[500 documents<br>why it happened]
    A --> R[Draft report<br>cause, evidence, ruled out]
    R --> F[Follow-up questions<br>same evidence, no new search]
    R --> H[A person approves<br>or rejects]
```

The agent decides each step: what to query, what to search and which documents to open. It stops when
it has an answer, or at 15 tool calls or 6 minutes.

## Decisions

An answer counts as solved if the cause is right and it cites at least one document that supports it.
When the evidence is not enough, the right answer is to say so. Code grades the answers, not another
model.

| Decision | Evidence |
| --- | --- |
| An agent that works in several steps | 7.33 of 10 cases on average, against 2 with a single search, over 60 documents |
| Keyword search (BM25) | 16 of 24 runs, the same as hybrid search with embeddings, over 500 documents |
| No reranker | Repeating saved searches, it found both key documents in 17 of 24 runs, against 16 for hybrid search |
| No query decomposition | 15 of 24 runs, and 3 of 6 on the cases without enough evidence, where keyword search got 6 of 6 |
| Mandatory evidence | The right cause without a document that supports it does not count |
| No agent framework | Not measured. It is one agent in a loop, and the review comes after it ends |

The 24 runs are the 8 cases that have a cause, three times each. The 16 of keyword search includes new
runs in place of four that Ollama cut short. Counting those four as failures, it was 13.

The hybrid search and the decomposition had to solve at least 4 more runs than keyword search to be
adopted. That rule was written before running them.

## Limits

- The company and its documents are made up.
- There are 10 cases, run three times each, and they were also used to adjust the project. This is not
  an independent final test.
- With 500 documents, the agent fails about a third of the runs on cases that have a cause. Read the
  evidence before trusting a report.
- The results hold for these short documents. They do not show that hybrid search is useless on other
  data.
- Qwen4 sometimes gets stuck writing `/////` and the run is lost. We did not find the cause.

## More detail

- [specs/](specs/): the design, the rules and the results of each stage, written as the work went on.
- [runs/](runs/): every recorded run, with its messages, tool calls, tokens and time.
- [answers/](answers/): the cases and the answer key. The agent cannot read this folder.

`uv run pytest` runs the tests, which need no model. Code under the [MIT license](LICENSE).
