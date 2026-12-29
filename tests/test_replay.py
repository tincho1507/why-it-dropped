import json

from why_it_dropped.replay import ROOT, agent_runs, best_ranks, bm25, compare, has_all, rrf
from why_it_dropped.replay import saved_queries as queries

STAGE_2 = list((ROOT / "runs").glob("20261229-0[23]*-agent-*.jsonl"))


def test_there_is_one_run_per_case_and_seed():
    runs = agent_runs(STAGE_2)
    assert [(r["case_id"], r["seed"]) for r in runs] == [
        (case, seed) for case in range(1, 9) for seed in (1, 2, 3)
    ]
    cut = [(r["case_id"], r["seed"]) for r in runs if r["stop_reason"] == "ollama_error"]
    assert cut == [(2, 3), (5, 1), (5, 2), (5, 3)]


def test_a_whole_run_beats_a_later_broken_one(tmp_path):
    base = {"system": "agent", "case_id": 1, "seed": 1, "tool_calls": []}
    lines = [
        {**base, "stop_reason": "answered", "n": 1},
        {**base, "stop_reason": "ollama_error", "n": 2},
        {**base, "case_id": 2, "stop_reason": "ollama_error", "n": 3},
        {**base, "case_id": 2, "stop_reason": "ollama_error", "n": 4},
    ]
    path = tmp_path / "x.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines))
    assert [r["n"] for r in agent_runs([path])] == [1, 4]
    assert [r["n"] for r in agent_runs([path], broken_try=0)] == [1, 3]


def test_bm25_repeats_every_saved_search_in_order(docs):
    search = bm25(docs.values())
    for run in agent_runs(STAGE_2):
        saved = [c["result"] for c in run["tool_calls"] if c["tool"] == "search_docs"]
        for query, result in zip(queries(run), saved, strict=True):
            listed = [line[:7] for line in result.splitlines() if line.startswith("DOC-")]
            assert search(query)[:5] == listed


def test_bm25_ignores_a_query_without_words(docs):
    assert bm25(docs.values())("?!") == []


def test_rrf_adds_the_inverse_of_each_position():
    # B: 1/62 + 1/61, A: 1/61, C: 1/62.
    assert rrf([["A", "B"], ["B", "C"]]) == ["B", "A", "C"]
    assert rrf([["B"], ["A"]]) == ["A", "B"]  # A tie goes to the lower id.


def test_best_rank_and_the_limit_of_five():
    ranks = best_ranks([["X", "A"], ["A", "X", "X1", "X2", "X3", "B"]], ["A", "B", "C"])
    assert ranks == {"A": 1, "B": 6, "C": None}
    assert not has_all({"A": 1, "B": 6})
    assert has_all({"A": 1, "B": 5})


def test_the_rule_needs_half_of_the_missing_runs_and_at_most_one_loss():
    base = [True, True, False, False, False]
    assert compare(base, [True, False, True, True, False])["passes"]
    assert not compare(base, [True, True, True, False, False])["passes"]
    assert not compare(base, [False, False, True, True, True])["passes"]
