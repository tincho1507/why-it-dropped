"""The grader, checked with invented answers."""

import json
from pathlib import Path

import pytest

from why_it_dropped.grade import grade

RUNS = Path(__file__).resolve().parents[1] / "runs"


def run(answer, stop="answered"):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return {"stop_reason": stop, "answer": text}


def answer(code, *evidence):
    return run({"cause_code": code, "evidence": list(evidence), "discarded": []})


HOLD = "supplier_delivery_hold"


@pytest.mark.parametrize(
    ("given", "by_code", "solved", "reason"),
    [
        (answer(HOLD, "DOC-037"), True, True, "solved"),
        (answer(HOLD, "DOC-048", "DOC-021", "DOC-012"), True, True, "solved"),
        (answer(HOLD, "DOC-048", "DOC-037"), True, True, "solved"),
        (answer(HOLD, "DOC-021"), True, False, "no_key_document"),
        (answer(HOLD, "DOC-012", "DOC-014"), True, False, "no_key_document"),
        (answer(HOLD), True, False, "no_key_document"),
        (answer(HOLD, "DOC-037", "DOC-012", "DOC-048", "DOC-021"), True, False,
         "too_many_citations"),
        (answer("competitor_offer", "DOC-037"), False, False, "wrong_code"),
        (answer("made_up_code", "DOC-037"), False, False, "invalid_answer"),
        (run("The supplier stopped delivering."), False, False, "invalid_answer"),
        (run('{"cause_code": "supplier_delivery_hold", '), False, False, "invalid_answer"),
        (run(""), False, False, "invalid_answer"),
        (run({"cause_code": HOLD, "evidence": "DOC-037"}), False, False, "invalid_answer"),
    ],
)  # fmt: skip
def test_case_with_a_cause(cases, given, by_code, solved, reason):
    result = grade(cases[1], given)
    assert (result["code_correct"], result["solved"], result["reason"]) == (by_code, solved, reason)


def test_unexplained_case_ignores_citations(cases):
    cited = answer("insufficient_evidence", "DOC-006", "DOC-014", "DOC-049", "DOC-021")
    assert grade(cases[10], cited)["solved"]
    assert not grade(cases[10], answer(HOLD, "DOC-037"))["solved"]


def test_a_limit_is_never_solved(cases):
    given = answer(HOLD, "DOC-037") | {"stop_reason": "tool_limit"}
    result = grade(cases[1], given)
    assert not result["solved"] and not result["code_correct"]
    assert result["reason"] == "tool_limit"


def test_json_inside_a_code_fence_is_accepted(cases):
    text = f'```json\n{{"cause_code": "{HOLD}", "evidence": ["DOC-037"]}}\n```'
    assert grade(cases[1], run(text))["solved"]


def copies(*answers):
    return run("\n\n".join(json.dumps(item) for item in answers))


GOOD = {"cause_code": HOLD, "evidence": ["DOC-037"], "discarded": []}


def test_identical_copies_count_as_one_answer(cases):
    assert grade(cases[1], copies(GOOD, GOOD))["solved"]
    reordered = (
        f"{json.dumps(GOOD)}\nIn short:\n{json.dumps(dict(reversed(GOOD.items())), indent=2)}"
    )
    assert grade(cases[1], run(reordered))["solved"]


@pytest.mark.parametrize(
    "other",
    [
        {**GOOD, "cause_code": "competitor_offer"},
        {**GOOD, "evidence": ["DOC-048"]},
        {**GOOD, "discarded": [{"explanation": "a", "reason": "b"}]},
        {"cause_code": HOLD},
    ],
)
def test_copies_that_differ_are_invalid(cases, other):
    assert grade(cases[1], copies(GOOD, other))["reason"] == "invalid_answer"
    assert grade(cases[1], copies(GOOD, GOOD, other))["reason"] == "invalid_answer"


@pytest.mark.parametrize("extra", [" }", " {", " {note}"])
def test_leftover_braces_are_still_invalid(cases, extra):
    assert grade(cases[1], run(json.dumps(GOOD) + extra))["reason"] == "invalid_answer"


def test_published_stage_1_grades_do_not_change(cases):
    """The 70 frozen runs get the same grade from the current grader."""
    records = [
        json.loads(line)
        for path in sorted(RUNS.glob("20261228-*-seed*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 70
    for record in records:
        assert grade(cases[record["case_id"]], record) == record["grade"]
