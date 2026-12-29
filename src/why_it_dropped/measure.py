"""Measure what the agent's searches showed, from the recorded runs."""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULT_HEAD = re.compile(r"^(DOC-\d+) \| ", re.MULTILINE)


def found_ids(run: dict) -> set[str]:
    """Return the ids listed by any search_docs call. Mentions inside excerpts do not count."""
    return {
        doc_id
        for call in run["tool_calls"]
        if call["tool"] == "search_docs"
        for doc_id in RESULT_HEAD.findall(call["result"])
    }


def main() -> None:
    """Print, for cases 1 to 8, which key documents each run never saw in its searches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="JSONL files of agent runs")
    args = parser.parse_args()

    cases = json.loads((ROOT / "answers" / "cases.json").read_text())["cases"]
    keys = {case["id"]: set(case["key_docs"]) for case in cases if case["key_docs"]}
    total = both = 0
    for path in args.files:
        for line in path.read_text(encoding="utf-8").splitlines():
            run = json.loads(line)
            if run["case_id"] not in keys or run["stop_reason"] == "ollama_error":
                continue
            missing = sorted(keys[run["case_id"]] - found_ids(run))
            total += 1
            both += not missing
            print(
                f"case {run['case_id']} seed {run['seed']} {run['grade']['reason']:<16}"
                f" missing: {', '.join(missing) or '-'}"
            )
    print(f"both key documents found in {both} of {total} runs")


if __name__ == "__main__":
    main()
