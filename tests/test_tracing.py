"""Traces are built from finished records, and nothing they do can reach a run."""

import json

import pytest
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from why_it_dropped import tracing
from why_it_dropped.agent import run_agent
from why_it_dropped.tools import Tools

USAGE = {"prompt_tokens": 10, "cached_tokens": 0, "output_tokens": 5, "output_seconds": 0.1}


@pytest.fixture
def record(db_path, docs):
    def ask(name, **arguments):
        return {"function": {"name": name, "arguments": arguments}}

    replies = [
        {
            "role": "assistant",
            "content": "",
            "thinking": "Look first.",
            "tool_calls": [ask("run_sql", query="SELECT 1"), ask("search_docs", query="blender")],
        },
        {"role": "assistant", "content": "", "tool_calls": [ask("read_doc", id="DOC-037")]},
        {"role": "assistant", "content": '{"cause_code": "insufficient_evidence"}'},
    ]
    run = run_agent("Why?", Tools(db_path, docs), lambda *_: (replies.pop(0), USAGE))
    meta = {"case_id": 1, "system": "agent", "attempt": 1, "model": "m", "num_ctx": 1, "seed": 1}
    grade = {"reason": "wrong_code", "code": "insufficient_evidence", "solved": False}
    record = {**meta, "model_parameters": {}, "question": "Why?", "grade": grade, **run}
    return json.loads(json.dumps(record))


def test_one_span_per_model_and_tool_call(record):
    exporter = InMemorySpanExporter()
    assert tracing.send(record, exporter)
    spans = sorted(exporter.get_finished_spans(), key=lambda span: (span.start_time, span.name))
    names = sorted(span.name for span in spans)
    assert names == [
        "case 1 agent seed 1",
        "model call 1",
        "model call 2",
        "model call 3",
        "read_doc",
        "run_sql",
        "search_docs",
    ]
    root = next(span for span in spans if span.parent is None)
    assert root.name == "case 1 agent seed 1"
    assert all(span.parent.span_id == root.context.span_id for span in spans if span is not root)
    by_name = {span.name: span.attributes for span in spans}
    assert by_name["read_doc"]["output.value"].startswith("DOC-037")
    last = by_name["model call 3"]
    assert last["llm.input_messages.6.message.role"] == "tool"
    assert "insufficient_evidence" in last["llm.output_messages.0.message.content"]
    assert "Look first." in by_name["model call 1"]["llm.output_messages.0.message.content"]


class Broken(SpanExporter):
    def export(self, spans):
        raise RuntimeError("Phoenix fell over")


class Refusing(SpanExporter):
    def export(self, spans):
        return SpanExportResult.FAILURE


@pytest.mark.parametrize("exporter", [Broken(), Refusing()])
def test_a_failing_exporter_never_raises(record, exporter):
    before = json.dumps(record)
    tracing.send(record, exporter)
    assert json.dumps(record) == before


def test_without_phoenix_nothing_is_sent(record, monkeypatch):
    monkeypatch.setattr(tracing, "PHOENIX", "http://127.0.0.1:9")
    assert tracing.send(record) is False


def test_a_malformed_record_never_raises(record):
    assert tracing.send({"case_id": 1}, InMemorySpanExporter()) is False
