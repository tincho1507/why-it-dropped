"""The loop, checked with a scripted model."""

import json
import time
from pathlib import Path

import pytest

from why_it_dropped import ollama
from why_it_dropped.agent import (
    AGENT_METHOD,
    IN_HAND_METHOD,
    MAX_TOOL_CALLS,
    run_agent,
    run_in_hand,
    run_single_search,
    run_sql_only,
)
from why_it_dropped.run import documents_in_hand
from why_it_dropped.tools import Tools

ROOT = Path(__file__).resolve().parents[1]
USAGE = {"prompt_tokens": 10, "cached_tokens": 0, "output_tokens": 5, "output_seconds": 0.1}
FINAL = {"role": "assistant", "content": '{"cause_code": "insufficient_evidence"}'}


@pytest.fixture(scope="module")
def tools(db_path, docs):
    return Tools(db_path, docs)


def request(name="run_sql", count=1, **arguments):
    call = {"function": {"name": name, "arguments": arguments or {"query": "SELECT 1"}}}
    return {"role": "assistant", "content": "", "tool_calls": [call] * count}


def scripted(*replies):
    replies = list(replies)
    return lambda messages, specs, deadline: (replies.pop(0), USAGE)


def test_answer_after_fifteen_calls_is_accepted(tools):
    run = run_agent("q", tools, scripted(*[request()] * MAX_TOOL_CALLS, FINAL))
    assert run["stop_reason"] == "answered"
    assert len(run["tool_calls"]) == 15
    assert run["output_tokens"] == 16 * 5


def test_sixteenth_call_stops_the_case(tools):
    run = run_agent("q", tools, scripted(request(count=14), request(count=2), FINAL))
    assert run["stop_reason"] == "tool_limit"
    assert len(run["tool_calls"]) == 15
    assert run["answer"] is None


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (ollama.DeadlineReached(), "time_limit"),
        (ollama.ContextFull("full"), "context_limit"),
        (ollama.OllamaError("down"), "ollama_error"),
    ],
)
def test_failures_are_recorded(tools, error, reason):
    def fail(*_):
        raise error

    assert run_agent("q", tools, fail)["stop_reason"] == reason


def test_sql_only_control_cannot_reach_documents(tools):
    seen = []

    def chat(messages, specs, deadline):
        seen.append([spec["function"]["name"] for spec in specs])
        return (request("read_doc", id="DOC-037") if len(seen) == 1 else FINAL), USAGE

    run = run_sql_only("q", tools, chat)
    assert seen[0] == ["run_sql"]
    assert run["tool_calls"][0]["result"] == "Unknown tool: read_doc"


def test_single_search_gets_full_documents_and_no_tools(tools, docs, cases):
    def chat(messages, specs, deadline):
        assert specs == []
        for doc_id, _ in tools.search_ids(cases[1]["question"]):
            assert docs[doc_id].body in messages[1]["content"]
        return FINAL, USAGE

    run = run_single_search(cases[1]["question"], tools, chat)
    assert len(run["retrieved"]) == 5
    assert run["stop_reason"] == "answered"


def test_prompts_do_not_leak_the_cases(tools, cases):
    for system in (run_agent, run_sql_only):
        prompt = system("q", tools, scripted(FINAL))["messages"][0]["content"]
        for case in cases.values():
            for lead in case["false_leads"]:
                assert lead["doc_id"] not in prompt
            assert not [d for d in case["key_docs"] if d in prompt]
        assert not [name for name in ("Brightwell", "Hartnell", "A-200") if name in prompt]


def test_agent_and_single_search_share_the_citation_rule(tools):
    rule = "cite up to 3 documents that, together with the data, support the cause."
    for system in (run_agent, run_single_search):
        prompt = system("q", tools, scripted(FINAL))["messages"][0]["content"]
        assert rule in prompt
        assert "by itself" not in prompt


def test_seed_reaches_ollama(monkeypatch):
    sent = []

    def fake_open(request, timeout):
        sent.append(json.loads(request.data))
        raise OSError("not sent")

    monkeypatch.setattr(ollama.urllib.request, "urlopen", fake_open)
    for seed in (1, 2, 3):
        with pytest.raises(ollama.OllamaError):
            ollama.chat([], [], time.monotonic() + 5, seed=seed)
    assert [body["options"] for body in sent] == [
        {"num_ctx": 32768, "seed": seed} for seed in (1, 2, 3)
    ]


def test_runs_can_be_saved_as_json(tools):
    json.dumps(run_agent("q", tools, scripted(request(), FINAL)))


def test_documents_in_hand_are_the_key_ones_and_the_one_against_the_rival(cases):
    expected = {
        1: {"DOC-048", "DOC-037", "DOC-012"},
        2: {"DOC-005", "DOC-033", "DOC-016"},
        3: {"DOC-018", "DOC-041"},
        4: {"DOC-009", "DOC-045"},
        5: {"DOC-052", "DOC-031", "DOC-060"},
        6: {"DOC-003", "DOC-039"},
        7: {"DOC-024", "DOC-056"},
        8: {"DOC-059", "DOC-035", "DOC-058"},
    }
    for case_id, ids in expected.items():
        orders = {tuple(documents_in_hand(cases[case_id], seed)) for seed in range(1, 20)}
        assert {frozenset(order) for order in orders} == {frozenset(ids)}
        assert len(orders) > 1  # The order changes with the seed, so it gives nothing away.
        assert documents_in_hand(cases[case_id], 1) == documents_in_hand(cases[case_id], 1)


def test_in_hand_has_sql_and_its_documents_only(tools, docs):
    seen = []

    def chat(messages, specs, deadline):
        seen.append(([spec["function"]["name"] for spec in specs], messages[1]["content"]))
        return (request("search_docs", query="x") if len(seen) == 1 else FINAL), USAGE

    run = run_in_hand("q", tools, chat, ["DOC-037", "DOC-012"])
    names, user = seen[0]
    assert names == ["run_sql"]
    assert docs["DOC-037"].body in user and docs["DOC-012"].body in user
    assert user.index("DOC-037 |") < user.index("DOC-012 |")
    assert not [
        word for word in ("key", "rival", "relevant") if word in user.split("Documents:")[0]
    ]
    assert run["tool_calls"][0]["result"] == "Unknown tool: search_docs"
    assert run["in_hand"] == ["DOC-037", "DOC-012"]


def test_in_hand_shares_everything_but_the_method(tools):
    def prompt(system):
        return system("q", tools, scripted(FINAL))["messages"][0]["content"]

    agent, in_hand = prompt(run_agent), prompt(run_in_hand)
    assert agent.replace(AGENT_METHOD, "") == in_hand.replace(IN_HAND_METHOD, "")
    assert AGENT_METHOD.split("Limits:")[1] == IN_HAND_METHOD.split("Limits:")[1]


def test_prompt_of_the_agent_is_the_one_of_stage_1(tools, cases):
    path = next((ROOT / "runs").glob("20261228-*-agent-seed1.jsonl"))
    recorded = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    current = run_agent(cases[1]["question"], tools, scripted(FINAL))
    assert current["messages"][:2] == recorded["messages"][:2]
