"""The measures, checked with invented runs and with the frozen runs of stage 1."""

import json
from pathlib import Path

from why_it_dropped.measure import found_ids

RUNS = Path(__file__).resolve().parents[1] / "runs"


def call(tool, result):
    return {"tool": tool, "arguments": {}, "result": result}


def test_only_search_results_count_as_found():
    run = {
        "tool_calls": [
            call("search_docs", "DOC-001 | 2025-01-06 | policy | Travel\n  see DOC-009 | too"),
            call("read_doc", "DOC-002 | 2025-02-11 | email\nTitle"),
            call("search_docs", "No documents match."),
        ]
    }
    assert found_ids(run) == {"DOC-001"}


def test_stage_1_reference(cases):
    """With 60 documents, 13 of the 24 agent runs on cases 1 to 8 saw both key documents."""
    seen = []
    for path in sorted(RUNS.glob("20261228-*-agent-seed*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            run = json.loads(line)
            if keys := set(cases[run["case_id"]]["key_docs"]):
                seen.append(keys <= found_ids(run))
    assert (sum(seen), len(seen)) == (13, 24)
