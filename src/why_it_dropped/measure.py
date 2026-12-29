"""Measure the recorded runs: solved cases, key documents, failure types and cost."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

LIMITS = {"tool_limit", "time_limit", "context_limit"}
FORMAT = {"invalid_answer", "too_many_citations"}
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


def opened_ids(run: dict) -> set[str]:
    """Return the ids of the documents that read_doc returned in full."""
    return {
        found[1]
        for call in run["tool_calls"]
        if call["tool"] == "read_doc" and (found := RESULT_HEAD.match(call["result"]))
    }


def failure_type(case: dict, run: dict) -> str | None:
    """Classify a run that was not solved. The first type that applies wins."""
    grade = run["grade"]
    if grade["solved"]:
        return None
    if grade["reason"] in FORMAT:
        return "format"
    searches = run["system"] not in ("in_hand", "sql_only")
    if searches and set(case["key_docs"]) - found_ids(run):
        return "search"
    if grade["reason"] in LIMITS:
        return "limit"
    return "reasoning"


def load_runs(paths: list[Path]) -> list[dict]:
    """Return one run per system, case and seed: the last one that Ollama did not break."""
    runs = {}
    for path in sorted(paths, key=lambda item: item.name):
        for line in path.read_text(encoding="utf-8").splitlines():
            run = json.loads(line)
            if run["stop_reason"] != "ollama_error":
                runs[run["system"], run["seed"], run["case_id"]] = run
    return [runs[key] for key in sorted(runs)]


def solved_per_run(runs: list[dict], cases: range, field: str = "solved") -> list[int]:
    """Return how many of the cases each seed solved."""
    seeds = sorted({run["seed"] for run in runs})
    return [
        sum(run["grade"][field] for run in runs if run["seed"] == seed and run["case_id"] in cases)
        for seed in seeds
    ]


def check_conditions(runs: list[dict], keys: dict[int, set[str]]) -> dict[str, tuple[float, bool]]:
    """Return the value of each stage 2 condition and whether it holds, on cases 1 to 8."""
    with_cause = range(1, 9)
    agent = [r for r in runs if r["system"] == "agent" and r["case_id"] in with_cause]
    in_hand = [r for r in runs if r["system"] == "in_hand" and r["case_id"] in with_cause]
    missing = sum(bool(keys[run["case_id"]] - found_ids(run)) for run in agent)
    ceiling = mean(solved_per_run(in_hand, with_cause))
    gap = ceiling - mean(solved_per_run(agent, with_cause))
    return {
        "1. runs of the agent that missed a key document (8 or more)": (missing, missing >= 8),
        "2. average solved with documents in hand (6 or more)": (ceiling, ceiling >= 6),
        "3. advantage over the agent (1.5 or more)": (gap, gap >= 1.5),
    }


def main() -> None:
    """Print one line per run, the figures of each system and the three conditions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="JSONL files of runs")
    args = parser.parse_args()

    cases = json.loads((ROOT / "answers" / "cases.json").read_text())["cases"]
    by_id = {case["id"]: case for case in cases}
    keys = {case["id"]: set(case["key_docs"]) for case in cases}
    runs = load_runs(args.files)
    for system in sorted({run["system"] for run in runs}):
        group = [run for run in runs if run["system"] == system]
        print(f"\n== {system}, {len(group)} runs")
        for run in group:
            key = keys[run["case_id"]]
            missing, unread = sorted(key - found_ids(run)), sorted(key - opened_ids(run))
            line = f"case {run['case_id']:>2} seed {run['seed']} {run['grade']['reason']:<18}"
            if system == "agent" and key:
                line += f" not found: {', '.join(missing) or '-':<17}"
                line += f" not opened: {', '.join(unread) or '-'}"
            print(line)
        for name, which in (("cases 1 to 8", range(1, 9)), ("cases 9 and 10", range(9, 11))):
            if any(run["case_id"] in which for run in group):
                full = solved_per_run(group, which)
                code = solved_per_run(group, which, "code_correct")
                print(f"{name}: solved {full}, average {mean(full):.2f}")
                print(f"{name}: right code {code}, average {mean(code):.2f}")
        if system == "agent":
            keyed = [run for run in group if keys[run["case_id"]]]
            found = sum(keys[run["case_id"]] <= found_ids(run) for run in keyed)
            opened = sum(keys[run["case_id"]] <= opened_ids(run) for run in keyed)
            print(f"both key documents found in {found} of {len(keyed)} runs, opened in {opened}")
        types = Counter(failure_type(by_id[run["case_id"]], run) for run in group)
        types.pop(None, None)
        print(f"failures: {dict(types) or 'none'}")
        for field in ("seconds", "prompt_tokens", "output_tokens"):
            print(f"average {field}: {mean(run[field] for run in group):,.0f}")
        print(f"average tool calls: {mean(len(run['tool_calls']) for run in group):.1f}")
    if {"agent", "in_hand"} <= {run["system"] for run in runs}:
        print("\n== conditions")
        for name, (value, holds) in check_conditions(runs, keys).items():
            print(f"{name}: {value:g} -> {'holds' if holds else 'fails'}")


if __name__ == "__main__":
    main()
