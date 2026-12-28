"""The loop, checked with a scripted model."""

import json
import time

import pytest

from why_it_dropped import ollama
from why_it_dropped.agent import MAX_TOOL_CALLS, run_agent, run_single_search, run_sql_only
from why_it_dropped.tools import Tools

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
