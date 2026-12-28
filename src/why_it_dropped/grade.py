"""Grade answers with code. No model is involved."""

import json

from why_it_dropped.agent import CODES

MAX_CITATIONS = 3


def parse_answer(text: str | None) -> dict | None:
    """Return the JSON object in the answer, or None if it is missing or malformed."""
    if not text or "{" not in text:
        return None
    try:
        answer = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return None
    if not isinstance(answer, dict) or answer.get("cause_code") not in CODES:
        return None
    evidence = answer.setdefault("evidence", [])
    if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
        return None
    return answer


def grade(case: dict, run: dict) -> dict[str, object]:
    """Grade one run by the full rule and by the cause code alone."""

    def result(code: str | None, by_code: bool, solved: bool, reason: str) -> dict[str, object]:
        return {"code": code, "code_correct": by_code, "solved": solved, "reason": reason}

    if run["stop_reason"] != "answered":
        return result(None, False, False, run["stop_reason"])
    answer = parse_answer(run["answer"])
    if answer is None:
        return result(None, False, False, "invalid_answer")
    code = answer["cause_code"]
    if code != case["correct_code"]:
        return result(code, False, False, "wrong_code")
    if code == "insufficient_evidence":
        return result(code, True, True, "solved")
    if len(answer["evidence"]) > MAX_CITATIONS:
        return result(code, True, False, "too_many_citations")
    if not set(answer["evidence"]) & set(case["key_docs"]):
        return result(code, True, False, "no_key_document")
    return result(code, True, True, "solved")
