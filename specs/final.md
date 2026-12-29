# Final stage: finish the tool and get it ready to publish

## Goal

A repo that anyone can understand in two minutes, open without a graphics card, and use in full
with Ollama.

| Piece | What it does |
| --- | --- |
| Page | Streamlit page to ask, follow the steps, and read the cause, the evidence and what was ruled out |
| Follow-up questions | Answers about a finished investigation, from the evidence it already found |
| Human review | A report is a draft until someone approves it, or rejects it with a reason |
| Demo without a model | Shows recorded investigations, with no Ollama and no heavy downloads |
| README | What it is, how to try it and why each decision was made |

## What does not change

The agent is the one that was evaluated: Qwen4, SQL, keyword search and the same limits. Its prompt,
the documents, the database, the answer key and the results stay as they are. LangGraph, several
agents and Qdrant are out. The hybrid search and the five explanations stay in the code of the
experiments, outside the tool.

## Page

- The page and the `ask` command call the same function, `investigate`.
- The steps appear while the agent works. At the end: cause, evidence, what was ruled out and time.
- Each cited document opens in full.
- The time is that of the investigation, as in the evaluations. Putting the conclusion into words
  is one more model call, made afterwards, and it is not included.
- The text of the page is in English. The answers are in the language of the question.

## Follow-up questions

The model gets the report, the calls the agent made with their results, exactly as the agent saw
them, and the cited documents in full. It has no tools. If that is not enough it says so, and the
page offers to start another investigation with that question, which can be edited first.

## Human review

A report starts as a draft. It can be approved, or rejected with a reason. Decisions are added to
`reviews.jsonl`, which Git ignores, and nothing reads them to change an answer.

## Demo

Four recorded runs of stage 2, all with BM25. The demo reads them from `runs/`, so it shows the
records themselves.

| Case | Seed | Why it is there |
| --- | --- | --- |
| 1 | 1 | Solved |
| 4 | 3 | Solved |
| 10 | 1 | The evidence is insufficient, and the agent says so |
| 7 | 3 | Wrong, and marked as wrong |

Follow-up questions are off, because they need the model, and the page says so. Reviews work.

## Messages

Each of these has a message that says what happened and what to do: Ollama is off, the model is
missing, Ollama cut the run with `/////`, a limit was reached, or the answer was not valid. Phoenix is
optional: if it is running the trace is sent, and if not nothing else changes.

## Commands

- `uv run demo`: the demo.
- `uv run app`: the full version. It builds the database the first time.

Both listen only on this computer and send no usage statistics.

## Contradictions found, and how they are solved

1. **The recorded runs have no conclusion in plain words.** The agent answers with a code, and the
   `ask` command puts it into words with one more model call, which stage 2 did not make. That call
   is made once for the four runs and saved in `src/why_it_dropped/demo.json`. The page says that it
   was written afterwards. The records do not change.
2. **The demo has to be tested with the README, which is written later.** The commands to run it are
   written now, in a first version of the README. The rest comes in part B.
3. **"16 of 24" is the corrected reference of stage 2C, not a single measurement.** It replaces four
   runs that Ollama cut. The original one was 13 of 24. The README must say so.
4. **"A right answer needs at least one document" does not hold for every case.** When the right
   answer is that the evidence is insufficient, no document is required.

## Done when

- In a clean folder, the demo opens following only the README, with Ollama off.
- A new question works from start to end on the full version.
- Every number in the README matches the files of results.
- The repo and its history hold no keys, personal paths, private addresses or specs in Spanish.
- The author has read the README and tried the page.
