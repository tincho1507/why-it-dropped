"""The measures, checked with invented runs and with the frozen runs of stage 1."""

import json
from collections import Counter
from pathlib import Path

import pytest

from why_it_dropped.measure import (
    check_conditions,
    failure_type,
    found_ids,
    load_runs,
    opened_ids,
)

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


def made(reason, *calls, system="agent", case_id=1, seed=1):
    solved = reason == "solved"
    return {
        "system": system,
        "case_id": case_id,
        "seed": seed,
        "stop_reason": reason if reason.endswith("limit") else "answered",
        "grade": {"reason": reason, "solved": solved, "code_correct": solved},
        "tool_calls": list(calls),
    }


ONE = call("search_docs", "DOC-048 | 2025-01-15 | contract | Supply agreement")
OTHER = call("search_docs", "DOC-037 | 2026-03-02 | email | Account")


def test_only_full_documents_count_as_opened():
    read = call("read_doc", "DOC-037 | 2026-03-02 | email\nAccount\n\nText")
    assert opened_ids(made("solved", ONE, read, call("read_doc", "Unknown document id: X"))) == {
        "DOC-037"
    }


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        (made("solved"), None),
        (made("invalid_answer"), "format"),
        (made("too_many_citations", ONE, OTHER), "format"),
        (made("wrong_code", ONE), "search"),
        (made("tool_limit", ONE), "search"),
        (made("tool_limit", ONE, OTHER), "limit"),
        (made("wrong_code", ONE, OTHER), "reasoning"),
        (made("no_key_document", ONE, OTHER), "reasoning"),
        (made("wrong_code", system="in_hand"), "reasoning"),
        (made("time_limit", system="in_hand"), "limit"),
        (made("wrong_code", case_id=10), "reasoning"),
    ],
)
def test_failure_types(cases, run, expected):
    assert failure_type(cases[run["case_id"]], run) == expected


def test_stage_1_failures_by_the_automatic_rule(cases):
    runs = load_runs(list(RUNS.glob("20261228-*-agent-seed*.jsonl")))
    types = Counter(failure_type(cases[run["case_id"]], run) for run in runs)
    assert len(runs) == 30
    assert types == {None: 22, "search": 7, "format": 1}


def test_a_repeated_run_replaces_the_one_ollama_broke(tmp_path):
    broken = made("solved") | {"stop_reason": "ollama_error"}
    for name, runs in (("a.jsonl", [made("wrong_code")]), ("b.jsonl", [made("solved"), broken])):
        (tmp_path / name).write_text("\n".join(json.dumps(run) for run in runs))
    [kept] = load_runs(list(tmp_path.glob("*.jsonl")))
    assert kept["grade"]["reason"] == "solved"


def test_conditions_use_cases_1_to_8(cases):
    keys = {case_id: set(case["key_docs"]) for case_id, case in cases.items()}
    runs = [made("wrong_code", case_id=c, seed=s) for c in range(1, 11) for s in (1, 2, 3)]
    runs += [
        made("solved" if c < 7 else "wrong_code", system="in_hand", case_id=c, seed=s)
        for c in range(1, 9)
        for s in (1, 2, 3)
    ]
    assert list(check_conditions(runs, keys).values()) == [(24, True), (6, True), (6, True)]
