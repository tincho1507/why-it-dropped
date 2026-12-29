"""Keep the decisions about the reports. Nothing reads them to change an answer."""

import json
from datetime import UTC, datetime
from pathlib import Path

REVIEWS = Path(__file__).resolve().parents[2] / "reviews.jsonl"


def save_review(report: dict, decision: str, reason: str) -> None:
    """Add a decision, "approved" or "rejected", with the conclusion it is about."""
    if decision not in ("approved", "rejected"):
        raise ValueError(f"unknown decision: {decision}")
    if decision == "rejected" and not reason.strip():
        raise ValueError("a rejection needs a reason")
    line = {
        "report_id": report["id"],
        "decided_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "decision": decision,
        "reason": reason.strip(),
        "question": report["question"],
        "answer": report["answer"],
        "cause": report["cause"],
    }
    with REVIEWS.open("a", encoding="utf-8") as file:
        file.write(json.dumps(line, ensure_ascii=False) + "\n")


def last_review(report_id: str) -> dict | None:
    """Return the last decision about a report, or None if it is still a draft."""
    if not REVIEWS.exists():
        return None
    lines = [json.loads(line) for line in REVIEWS.read_text(encoding="utf-8").splitlines()]
    return next((line for line in reversed(lines) if line["report_id"] == report_id), None)
