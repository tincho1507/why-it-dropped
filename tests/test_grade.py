"""The grader, checked with invented answers."""

import json

import pytest

from why_it_dropped.grade import grade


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
