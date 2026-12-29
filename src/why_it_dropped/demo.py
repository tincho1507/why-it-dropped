"""The recorded investigations of the demo.

demo.json says which runs are shown and holds their conclusions in words, which stage 2 did not
write. To write them again with the model: uv run python -m why_it_dropped.demo
"""

import json
from functools import partial
from pathlib import Path

from why_it_dropped import ollama
from why_it_dropped.documents import load_documents
from why_it_dropped.grade import parse_answer
from why_it_dropped.investigation import check_ready, explain, make_report

RUNS = Path(__file__).resolve().parents[2] / "runs"
DEMO = Path(__file__).with_name("demo.json")


def _record(entry: dict) -> dict:
    """Return the run of an entry as it was recorded."""
    with (RUNS / entry["file"]).open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    return next(r for r in records if r["case_id"] == entry["case_id"])


def demo_reports() -> list[dict]:
    """Return the four recorded investigations as reports."""
    reports = []
    for entry in json.loads(DEMO.read_text(encoding="utf-8")):
        run = _record(entry)
        name = f"demo-case{entry['case_id']}-seed{run['seed']}"
        report = make_report(name, run["question"], run, entry["cause"], entry["discarded"])
        reports.append({**report, "label": entry["label"], "wrong": entry["wrong"]})
    return reports


def main() -> None:
    """Write the four conclusions in words and save them."""
    check_ready()
    documents = load_documents()
    entries = json.loads(DEMO.read_text(encoding="utf-8"))
    for entry in entries:
        run = _record(entry)
        chat = partial(ollama.chat, seed=run["seed"])
        entry["cause"], entry["discarded"] = explain(
            run["question"], parse_answer(run["answer"]), documents, chat
        )
    DEMO.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
