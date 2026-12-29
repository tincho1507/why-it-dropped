"""The figures of the README come from the recorded runs."""

import json
from collections.abc import Iterable
from pathlib import Path

from why_it_dropped.stage_2c import reference

ROOT = Path(__file__).resolve().parents[1]
README = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())


def read(pattern):
    paths = sorted((ROOT / "runs").glob(pattern))
    return [[json.loads(line) for line in path.open(encoding="utf-8")] for path in paths]


def solved(runs: Iterable[dict], cases=range(1, 11)) -> int:
    return sum(run["grade"]["solved"] for run in runs if run["case_id"] in cases)


def average(files):
    assert [len(runs) for runs in files] == [10, 10, 10]
    return sum(map(solved, files)) / 3


def test_several_steps_against_a_single_search():
    agent = average(read("20261228-22*-agent-seed*.jsonl"))
    single = average(read("20261228-23*-single_search-seed*.jsonl"))
    assert f"{agent:.2f} of 10 cases on average, against {single:.0f} with a single" in README


def test_keyword_search_against_the_variants():
    corrected, original = reference()
    keyword = solved(corrected.values(), range(1, 9))
    (records,) = read("stage-2c/runs.jsonl")
    hybrid, decomposed = (
        [run for run in records if run["system"] == system] for system in ("hybrid", "decomposed")
    )
    assert len(hybrid) == len(decomposed) == 30
    assert keyword == solved(hybrid, range(1, 9)), "the README says they are the same"
    assert f"{keyword} of 24 runs, the same as hybrid" in README
    without_cause = solved(decomposed, (9, 10)), solved(corrected.values(), (9, 10))
    assert f"{solved(decomposed, range(1, 9))} of 24 runs, and {without_cause[0]} of 6" in README
    assert f"keyword search got {without_cause[1]} of 6" in README
    assert len(corrected) - len(original) == 4, "the original runs do not include the four cut ones"
    assert f"it was {solved(original.values(), range(1, 9))}." in README


def test_the_reranker():
    replay = json.loads((ROOT / "runs" / "stage-2b" / "replay.json").read_text())["main"]
    reranked, hybrid = (replay[name]["found"] for name in ("e. hybrid, reranked", "d. hybrid"))
    assert f"in {reranked} of 24 runs, against {hybrid} for hybrid" in README
