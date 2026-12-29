# Stage 2: five hundred documents, and how much better search could help

Status: proposals approved at stop 1, with the additions noted below.

## Goal

Measure how much room there is for better search to help the agent, before building any better
search. The company grows from 60 to 500 documents with the same 10 cases, and the agent is
compared with a version that starts with the right documents in hand.

Out of scope: embeddings, reranking, LangGraph, Qdrant, multi-agent, new cases, README.

Frozen from stage 1: the 60 documents, the database, the questions, the cause codes, the answer
key, the limits, the prompt of the agent and its tools.

## Starting point

| Stage 1, 60 documents | Result |
| --- | --- |
| Agent, average of 3 runs | 7.33 of 10 |
| Single search, average of 3 runs | 2 of 10 |
| SQL only, by code | 4 of 10 |
| Agent runs on cases 1 to 8 where both key documents came up in a search | 13 of 24 |

The last row comes from `python -m why_it_dropped.measure` on the frozen runs. The 11 runs that
missed a key document are: case 1 once, case 2 twice, case 5 three times, case 6 twice, case 7
three times. Four of those 11 were still solved.

## The 440 new documents

| Group | Count | What they are |
| --- | --- | --- |
| Similar to a case | 120 | 12 per case: same product in another month, same zone with another product, another contract with the same supplier |
| Ordinary life | 320 | Meetings, orders, complaints, collections, staff, policies, news |

- Ids `DOC-061` to `DOC-500`, in no order that reveals the group, the case or the date.
- Same format as stage 1: English, at most 250 words, the same six types.
- 100 come from templates, filled in from the database: 64 Friday stock counts (weeks and zones
  taken in a fixed rotation), 18 monthly totals of units delivered per zone and 18 of units
  returned per zone. The other 340 are written one by one.
- `answers/calendar.csv` lists every planned document before it is written: id, date, type, group,
  case, template, zone, product, people, fact, and how it differs from its case. It lives in
  `answers/` because it names the cases, and no tool of the agent can reach that folder.
- `answers/figures.json` holds, for each figure about sales, prices, stock, returns or shipping
  in a new document, the query that gives it. A test runs them all.

### What no new document may do

1. Prove the cause of a case, alone or together with SQL.
2. Offer another possible cause for a case. This includes a hint without proof.
3. Resolve cases 9 and 10, or guess at them.
4. Contradict one of the 60 documents or the database.
5. Contain a cause code, or a value that joins two key documents: `4471`, `PL-31`, `LT-2507-3`,
   `RC-7`, `MH-118`, `VX-55`. The names that would work as a second link are also out: Harland
   Receivables, Valdera Industrial, Meridian Hotels, Brandt Materials Testing.

### Quiet windows

In these places and dates, a new document may only report facts that cannot move sales, returns or
margin. No shortages, delays, staffing trouble, price talk, rival offers or lost customers.

| Case | Where | When |
| --- | --- | --- |
| 1 | North | 2026-02-15 to 2026-04-05 |
| 2 | South | 2025-10-15 to 2025-12-05 |
| 3 | East | 2026-01-05 to 2026-03-05 |
| 4 | West, and anything about the C-310 | 2025-07-15 to 2025-09-10 |
| 5 | Shipping, packaging and margin, all zones | 2025-11-10 to 2026-01-15 |
| 6 | North | 2025-12-28 to 2026-02-05 |
| 7 | D-050, all zones | 2025-05-20 to 2025-08-05 |
| 8 | E-420, all zones | 2026-02-10 to 2026-06-30 |
| 9 | West, and anything about irons or steamers | 2025-09-15 to 2025-11-10 |
| 10 | East, and anything about the A-200 | 2026-03-20 to 2026-05-10 |

Template reports may cover these windows, since they only repeat figures that SQL already shows.

### Style, added at stop 1

- At most a third of the documents similar to a case may say that nothing came of it. The others are
  ruled out only by date, zone, product or customer. `says_harmless` in the calendar marks them.
- At most one document in ten jokes, and not always at the end. `humour` marks them.
- Lengths and forms vary: two-line mails, threads, forwards, dry minutes, vague subjects, some
  typing errors. Not every matter is closed.
- `answers/people.csv` says from when until when each person works. A test checks that nobody
  writes, attends or signs outside those dates. Bill Tasker leaves on 2025-12-12. That agrees with
  DOC-057, a false lead of case 6: he retired before Christmas after nineteen years, and Rosa
  Delgado, who ran nights there for four years, becomes shift lead on 2026-01-05. She covers in
  between.

These rules make the documents believable. They are not meant to make search fail.

### How they are written

Claude writes them, not the model under test. Nobody runs the questions, the agent or any search
over the new documents while writing. Documents are corrected only when they break a rule above,
never because search finds or misses them. Every correction made in the review is listed here.

### Review of the 440 documents

Every new document was checked against the ten cases and against every cause code, not only against
the case it resembles. The 100 template reports repeat figures that SQL already shows. Seven
documents were changed in this review:

| Document | Case | What it could suggest | Change |
| --- | --- | --- | --- |
| DOC-298 | 10 | Customer service short of people in April 2026 | Absence removed |
| DOC-369 | 10 | Slow picking of blenders in the east in April 2026 | Extra work removed |
| DOC-400 | 10 | Missed deliveries at an eastern shop in April 2026 | Dead doorbell removed |
| DOC-117 | 9, 10 | A new label on irons and blenders | Products no longer named |
| DOC-367 | 9 | A change at the carrier starting in October 2025 | Starts in September |
| DOC-188 | 7 | A rival kettle in the south | Sentence removed |
| DOC-082 | 5 | A cost increase starting in December 2025 | Sentence removed |

Three more were corrected right after the first batch: DOC-222 (it contradicted the price register
and hinted at case 2), DOC-416 (a rival kettle, case 7) and DOC-080 (it declared itself irrelevant).
In DOC-117 the starting date had also been moved away from spring 2026.

No document was changed because of what a search returns. No search was run while writing.

## Systems

| System | Documents | Tools | Cases | Runs |
| --- | --- | --- | --- | --- |
| Agent with BM25 | Searches the 500 | `run_sql`, `search_docs`, `read_doc` | 1 to 10 | 30 |
| Agent with documents in hand | Gets them at the start | `run_sql` | 1 to 8 | 24 |

Both run with seeds 1, 2 and 3, the same model, the same limits and the same answer instructions.

The second system receives the two key documents plus the document that rules out the rival, in
full, shuffled, and with no note about which is which.

| Case | Documents in hand |
| --- | --- |
| 1 | DOC-048, DOC-037, DOC-012 |
| 2 | DOC-005, DOC-033, DOC-016 |
| 3 | DOC-018, DOC-041 |
| 4 | DOC-009, DOC-045 |
| 5 | DOC-052, DOC-031, DOC-060 |
| 6 | DOC-003, DOC-039 |
| 7 | DOC-024, DOC-056 |
| 8 | DOC-059, DOC-035, DOC-058 |

## Measures

| Measure | Definition |
| --- | --- |
| Solved | The stage 1 rule: correct code and at least one key document, at most 3 citations |
| Key documents found | Both appear as results of some `search_docs` call of the run |
| Key documents opened | Both were returned by `read_doc` |
| Failure type | Search, reasoning, limit or format, as set out below |
| Cost | Seconds, tokens and tool calls |

## Traces

Phoenix runs locally and shows each model call, SQL query, search and opened document. The JSONL
file stays the official record. It is written first, and no Phoenix error may stop or change a run.

- `scripts/phoenix.sh` starts Phoenix 23.4.0 in an isolated environment, on this machine only.
- Each trace is built from the finished record, after its line is in the JSONL file. If Phoenix was
  off, `python -m why_it_dropped.tracing runs/<file>.jsonl` sends the runs later.
- For this, each run also records when every model and tool call started and ended. The prompt,
  the tools and the limits of the agent are the same as in stage 1, and a test compares the prompt
  with the one in the stage 1 records.

## Decision

All three conditions are measured on cases 1 to 8.

1. In at least 8 of the 24 runs of the agent with BM25, some key document never came up.
2. With the documents in hand, the agent solves 6 or more of the 8 cases on average.
3. That version solves at least 1.5 more cases on average than the one that searches.

| Result | Meaning | Action |
| --- | --- | --- |
| All three hold | There is room for better search | Stage 2B: 40 cases |
| 1 or 3 fails | BM25 is enough | Stop the comparison and rethink |
| 2 fails | The problem is the model or the cases | Review those runs before investing more |

No adjustment is allowed in this stage. Eight cases repeated three times give a coarse signal.

## Grader change

An answer that repeats its JSON object is accepted if all copies hold the same content. Copies that
differ anywhere, including in `discarded`, stay invalid. Key order and spacing do not matter.

The published results of stage 1 do not change, and a test checks all 70 grades. The one stage 1
run that failed on format (case 3, seed 3) stays invalid: its two copies agree on the code and
the citations, but the wording of `discarded` differs.

## Ambiguities and approved resolutions

1. **Condition 1 already holds with 60 documents.** 11 of 24 runs missed a key document, and the
   threshold is 8. So condition 1 cannot show by itself that growing the company made search
   harder. Proposal: keep the threshold, report the 60-document figure next to it, and let
   condition 3 carry the weight.
2. **Two decision rows can apply at once.** Condition 2 can fail together with 1 or 3. Proposal:
   condition 2 goes first, because without it the gap in condition 3 does not measure search.
3. **A failed run can fit several failure types.** Proposal, in this order: format (invalid answer
   or more than 3 citations), search (a key document never came up), limit (tool calls, time or
   context), reasoning (everything else). Cases 9 and 10 have no key documents, so they skip search.
   The second system cannot have search failures.
4. **Stage 1 counted its failures differently.** It reported 4 search, 3 reasoning and 1 format.
   The rule above gives 7 search and 1 format, because the letter that settles case 7 never came up
   in those 3 runs. Proposal: compare both stages with the rule above, and quote the published
   count once. The manual reading of each failure is reported separately. In case 7, for instance,
   there was also a clue in the results that the agent never opened.
5. **The second system has an easier citation rule.** In cases 3, 4, 6 and 7 every document in hand
   is a key document, so citing anything passes. Its result is an upper bound that also includes
   not having to discard noise. Proposal: accept it, say so, and compare both systems by the code
   alone as a separate figure. The decision uses the full rule.
6. **"The same instructions" cannot be the whole prompt.** The agent's method tells it to search.
   Proposal: replace only that paragraph and keep the rest word for word.
7. **Some stage 1 tests describe the whole collection.** They fix 60 documents and list every
   document that mentions the F-015 or the east. Proposal: keep them on the original 60 and add new
   tests for the other 440. The replay of the expected paths also stays on the 60, since running it
   on 500 would be a search test in disguise.
8. **"Do not adjust" against "correct those that fail".** Proposal: the review may change a new
   document only to meet the rules above, and each change is recorded.
