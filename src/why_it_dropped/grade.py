"""Grade answers with code. No model is involved."""

import json

from why_it_dropped.agent import CODES

MAX_CITATIONS = 3


def _json_objects(text: str) -> list[dict] | None:
    """Return every top-level JSON object in the text, or None if any brace is left over."""
    decoder = json.JSONDecoder()
    objects, position = [], 0
    while (start := text.find("{", position)) != -1:
        if "}" in text[position:start]:
            return None
        try:
            found, position = decoder.raw_decode(text, start)
        except ValueError:
            return None
        objects.append(found)
    return None if "}" in text[position:] else objects


def parse_answer(text: str | None) -> dict | None:
    """Return the JSON object in the answer, or None if it is missing or malformed.

    A repeated object is accepted only if every copy holds exactly the same content.
    """
    objects = _json_objects(text or "")
    if not objects or any(copy != objects[0] for copy in objects[1:]):
        return None
    answer = objects[0]
    if answer.get("cause_code") not in CODES:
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
