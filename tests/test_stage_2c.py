"""The hybrid search, the step with five explanations and the rule, without any real model."""

import json

import pytest
from test_agent import FINAL, USAGE, request, scripted

from why_it_dropped import stage_2c
from why_it_dropped.agent import (
    AGENT_METHOD,
    CODES,
    DECOMPOSED_METHOD,
    MAX_TOOL_CALLS,
    run_agent,
    run_decomposed,
)
from why_it_dropped.hybrid import HybridTools
from why_it_dropped.measure import found_ids
from why_it_dropped.replay import bm25, rrf
from why_it_dropped.tools import EXPLANATIONS_TOOL, Tools
from why_it_dropped.tracing import _build

QUERIES = ["price list", "lorry late", "customer credit", "staff rota", "price list south"]
FIVE = [{"explanation": f"Reason {n}", "query": query} for n, query in enumerate(QUERIES)]


def fake_embeddings(query):
    return ["DOC-300", "DOC-037", "DOC-001"]


@pytest.fixture(scope="module")
def tools(db_path, docs):
    return HybridTools(db_path, docs, fake_embeddings)


def explain(explanations=FIVE):
    return request("search_explanations", explanations=explanations)


def test_hybrid_search_joins_both_rankings_and_keeps_the_format(tools, docs, db_path):
    query = "price list south"
    expected = rrf([bm25(docs.values())(query), fake_embeddings(query)])[:5]
    assert [doc_id for doc_id, _ in tools.search_ids(query)] == expected
    plain = dict(Tools(db_path, docs).search_ids(query))
    hybrid = dict(tools.search_ids(query))
    shared = plain.keys() & hybrid.keys()
    assert shared and all(plain[doc_id] == hybrid[doc_id] for doc_id in shared)


def test_a_document_without_words_of_the_query_shows_its_start(tools, docs):
    found = dict(tools.search_ids("zzzz"))
    assert list(found) == ["DOC-300", "DOC-037", "DOC-001"]
    assert found["DOC-037"].split()[:10] == docs["DOC-037"].body.split()[:10]


def test_variant_a_has_the_prompt_and_tools_of_the_agent(tools, db_path, docs):
    seen = []

    def chat(messages, specs, deadline):
        seen.append(json.dumps([messages, specs]))
        return FINAL, USAGE

    run_agent("q", tools, chat)
    run_agent("q", Tools(db_path, docs), chat)
    assert seen[0] == seen[1]
    assert stage_2c.SYSTEMS["hybrid"] is run_agent


def test_the_explanations_count_as_five_searches_and_show_each_document_once(tools):
    run = run_decomposed("q", tools, scripted(request(), explain(), FINAL))
    calls = run["tool_calls"]
    assert [c["tool"] for c in calls] == ["run_sql"] + ["search_docs"] * 5
    assert [c["arguments"]["query"] for c in calls[1:]] == QUERIES
    shown = run["messages"][-2]["content"]
    assert "[tool call 6 of 15]" in shown
    listed = [line[:7] for line in shown.splitlines() if line.startswith("DOC-")]
    assert len(listed) == len(set(listed))
    assert set(listed) == found_ids(run)


def test_the_explanations_come_after_sql_before_the_documents_and_once(tools):
    replies = [
        explain(),
        request(),
        request("search_docs", query="price"),
        request("read_doc", id="DOC-037"),
        explain(),
        explain(),
        request("read_doc", id="DOC-037"),
        FINAL,
    ]
    calls = run_decomposed("q", tools, scripted(*replies))["tool_calls"]
    refused = [n for n, call in enumerate(calls) if call["result"].startswith("Refused")]
    assert refused == [0, 2, 3, 9]
    assert len(calls) == 11
    assert calls[-1]["result"].startswith("DOC-037 | ")


def test_the_usual_agent_never_gets_a_refusal(tools):
    run = run_agent("q", tools, scripted(request("read_doc", id="DOC-037"), explain(), FINAL))
    assert run["tool_calls"][0]["result"].startswith("DOC-037 | ")
    assert run["tool_calls"][1]["result"] == "Unknown tool: search_explanations"


@pytest.mark.parametrize(
    "bad",
    [
        FIVE[:4],
        [*FIVE[:4], FIVE[0]],
        [*FIVE[:4], {"explanation": "x"}],
        [*FIVE[:4], {"explanation": "x", "query": " "}],
        "nothing",
        None,
        [],
    ],
)
def test_wrong_explanations_count_as_one_call_and_can_be_repeated(tools, bad):
    run = run_decomposed("q", tools, scripted(request(), explain(bad), explain(), FINAL))
    assert run["tool_calls"][1]["result"].startswith("Bad arguments")
    assert len(run["tool_calls"]) == 7


def test_explanations_written_as_text_are_read(tools):
    run = run_decomposed("q", tools, scripted(request(), explain(json.dumps(FIVE)), FINAL))
    assert len(run["tool_calls"]) == 6


@pytest.mark.parametrize(("before", "reason"), [(10, "answered"), (11, "tool_limit")])
def test_the_five_searches_must_fit_in_the_limit(tools, before, reason):
    run = run_decomposed("q", tools, scripted(request(count=before), explain(), FINAL))
    assert run["stop_reason"] == reason
    assert len(run["tool_calls"]) <= MAX_TOOL_CALLS


def test_the_new_instruction_is_general(cases, docs):
    new = (DECOMPOSED_METHOD + json.dumps(EXPLANATIONS_TOOL)).lower()
    words = ["DOC-", "A-200", "B-110", "C-310", "D-050", "E-420", "F-015", "north", "south"]
    words += ["east", "west", "supplier", "carrier", "price", "credit", "warehouse", "route"]
    words += ["competitor", "stock", "damage", "defect", *CODES]
    assert not [word for word in words if word.lower() in new]
    steps = AGENT_METHOD.split("1. ")[1].split("Limits:")[0]
    for line in steps.splitlines():
        assert line.lstrip("0123456789. ") in DECOMPOSED_METHOD


def test_a_trace_keeps_the_order_when_one_message_holds_five_searches(tools, cases):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    run = run_decomposed("q", tools, scripted(request(), explain(), FINAL))
    grade = {"solved": False, "reason": "wrong_code", "code": None}
    record = {"case_id": 1, "system": "decomposed", "seed": 1, "attempt": 1, "question": "q"}
    record |= {"model": "m", "num_ctx": 1, "model_parameters": {}, "grade": grade, **run}
    _build(provider.get_tracer("t"), record)
    spans = {span.name: span for span in exporter.get_finished_spans()}
    output = spans["model call 3"].attributes["llm.output_messages.0.message.content"]
    assert output == FINAL["content"]


def test_the_plan_pairs_both_variants_and_alternates_the_first(cases):
    jobs = list(stage_2c.plan(list(cases)))
    assert len(jobs) == len(set(jobs)) == 60
    pairs = [(jobs[n], jobs[n + 1]) for n in range(0, 60, 2)]
    assert all(one[:2] == two[:2] for one, two in pairs)
    assert sum(one[2] == "hybrid" for one, _ in pairs) == 15


def test_a_cut_run_is_repeated_twice_on_a_new_load(tmp_path, tools, cases, monkeypatch):
    loads = []
    monkeypatch.setattr(stage_2c, "FOLDER", tmp_path)
    monkeypatch.setattr(stage_2c, "_unload", lambda: loads.append(1))
    monkeypatch.setattr(stage_2c.ollama, "load_model", lambda: None)
    monkeypatch.setattr(stage_2c, "_save_log", lambda record: "log")
    monkeypatch.setattr(stage_2c.tracing, "send", lambda record: None)

    def solve(question, tools, chat):
        def broken(*_):
            raise stage_2c.ollama.OllamaError("cut")

        return run_agent(question, tools, broken)

    output = tmp_path / "runs.jsonl"
    stage_2c.run_until_whole("hybrid", solve, cases[1], 1, tools, output, {})
    records = stage_2c._read(output)
    assert [r["attempt"] for r in records] == [1, 2, 3] and len(loads) == 3
    assert stage_2c._finished(records) == {(1, 1, "hybrid")}
    assert stage_2c._finished(records[:2]) == set()


def test_the_reference_replaces_only_the_cut_runs():
    corrected, original = stage_2c.reference()
    assert len(original) == 26
    assert stage_2c._solved(original, range(1, 9)) == 13
    assert {key for key in corrected if key not in original} <= {(2, 3), (5, 1), (5, 2), (5, 3)}
    assert all(corrected[key] is original[key] for key in original)


def test_the_rule():
    assert stage_2c.passes(15, 19, 5)
    assert not stage_2c.passes(15, 18, 6)
    assert not stage_2c.passes(15, 24, 4)
