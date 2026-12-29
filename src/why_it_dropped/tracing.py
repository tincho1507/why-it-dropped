"""Show recorded runs in a local Phoenix.

A trace is built from a finished record, once the JSONL line is on disk. Phoenix takes no part while
the agent works, so it can neither stop nor change a run. Traces that were not sent can be sent
later: python -m why_it_dropped.tracing runs/<file>.jsonl
"""

import argparse
import json
import logging
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolCallAttributes,
)
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span, Status, StatusCode, Tracer

PHOENIX = "http://127.0.0.1:6006"
PROJECT = "why-it-dropped"
TIMEOUT_SECONDS = 5


def _kind(kind: OpenInferenceSpanKindValues) -> dict[str, str]:
    return {SpanAttributes.OPENINFERENCE_SPAN_KIND: kind.value}


def _messages(prefix: str, messages: list[dict]) -> dict[str, str]:
    """Flatten chat messages into the attributes that Phoenix displays."""
    flat = {}
    for index, message in enumerate(messages):
        base = f"{prefix}.{index}"
        flat[f"{base}.{MessageAttributes.MESSAGE_ROLE}"] = message["role"]
        parts = []
        if message.get("thinking"):
            parts.append(f"[thinking]\n{message['thinking']}")
        if message.get("content"):
            parts.append(message["content"])
        flat[f"{base}.{MessageAttributes.MESSAGE_CONTENT}"] = "\n\n".join(parts)
        for number, call in enumerate(message.get("tool_calls") or []):
            tool = f"{base}.{MessageAttributes.MESSAGE_TOOL_CALLS}.{number}"
            function = call["function"]
            flat[f"{tool}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"] = function["name"]
            flat[f"{tool}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"] = json.dumps(
                function["arguments"], ensure_ascii=False
            )
    return flat


def _model_span(
    tracer: Tracer, record: dict, index: int, sent: int, at: Callable[[float], int]
) -> None:
    turn, messages = record["turns"][index], record["messages"]
    span = tracer.start_span(
        f"model call {index + 1}",
        start_time=at(turn["start_seconds"]),
        attributes={
            **_kind(OpenInferenceSpanKindValues.LLM),
            SpanAttributes.LLM_MODEL_NAME: record["model"],
            SpanAttributes.LLM_INVOCATION_PARAMETERS: json.dumps(
                {"num_ctx": record["num_ctx"], "seed": record["seed"], **record["model_parameters"]}
            ),
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT: turn["prompt_tokens"],
            SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: turn["output_tokens"],
            SpanAttributes.LLM_TOKEN_COUNT_TOTAL: turn["prompt_tokens"] + turn["output_tokens"],
            **_messages(SpanAttributes.LLM_INPUT_MESSAGES, messages[:sent]),
            **_messages(SpanAttributes.LLM_OUTPUT_MESSAGES, [messages[sent]]),
        },
    )
    span.set_status(Status(StatusCode.OK))
    span.end(at(turn["end_seconds"]))


def _tool_span(tracer: Tracer, call: dict, at: Callable[[float], int]) -> None:
    arguments = call["arguments"]
    text = next(iter(arguments.values())) if len(arguments) == 1 else json.dumps(arguments)
    span = tracer.start_span(
        call["tool"],
        start_time=at(call["start_seconds"]),
        attributes={
            **_kind(OpenInferenceSpanKindValues.TOOL),
            SpanAttributes.TOOL_NAME: call["tool"],
            SpanAttributes.INPUT_VALUE: str(text),
            SpanAttributes.OUTPUT_VALUE: call["result"],
        },
    )
    failed = call["result"].startswith(("SQL error", "Unknown", "Bad arguments"))
    span.set_status(Status(StatusCode.ERROR if failed else StatusCode.OK))
    span.end(at(call["end_seconds"]))


def _build(tracer: Tracer, record: dict) -> Span:
    """Create the root span of a run and one child for each model and tool call."""

    def at(seconds: float) -> int:
        return int((record["started_at"] + seconds) * 1e9)

    grade = record["grade"]
    root = tracer.start_span(
        f"case {record['case_id']} {record['system']} seed {record['seed']}",
        start_time=at(0),
        attributes={
            **_kind(OpenInferenceSpanKindValues.AGENT),
            SpanAttributes.INPUT_VALUE: record["question"],
            SpanAttributes.OUTPUT_VALUE: record["answer"] or f"[stopped: {record['stop_reason']}]",
            SpanAttributes.SESSION_ID: f"{record['system']}-seed{record['seed']}",
            SpanAttributes.METADATA: json.dumps(
                {
                    "case_id": record["case_id"],
                    "system": record["system"],
                    "seed": record["seed"],
                    "attempt": record["attempt"],
                    "stop_reason": record["stop_reason"],
                    "result": grade["reason"],
                    "code": grade["code"],
                }
            ),
        },
    )
    with trace.use_span(root, end_on_exit=False):
        calls = {}
        for call in record["tool_calls"]:
            calls.setdefault(call["turn"], []).append(call)
        # The conversation starts with the system and user messages, then alternates one reply
        # with the results of its tool calls.
        sent = 2
        for index in range(len(record["turns"])):
            _model_span(tracer, record, index, sent, at)
            for call in calls.get(index, []):
                _tool_span(tracer, call, at)
            sent += 1 + len(calls.get(index, []))
    root.set_status(Status(StatusCode.OK if grade["solved"] else StatusCode.ERROR))
    root.end(at(record["seconds"]))
    return root


def _reachable() -> bool:
    try:
        with urllib.request.urlopen(f"{PHOENIX}/healthz", timeout=2):
            return True
    except urllib.error.HTTPError:
        return True
    except OSError:
        return False


def send(record: dict, exporter: SpanExporter | None = None) -> bool:
    """Send one recorded run to Phoenix. Problems are printed and never raised."""
    try:
        if exporter is None:
            if not _reachable():
                print("  Phoenix is not running, trace not sent (the JSONL has the run)")
                return False
            exporter = OTLPSpanExporter(endpoint=f"{PHOENIX}/v1/traces", timeout=TIMEOUT_SECONDS)
        logging.getLogger("opentelemetry").setLevel(logging.CRITICAL)
        provider = TracerProvider(
            resource=Resource({ResourceAttributes.PROJECT_NAME: PROJECT}), shutdown_on_exit=False
        )
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        _build(provider.get_tracer(__name__), record)
        provider.shutdown()
        return True
    except Exception as error:  # A trace is never worth a run.
        print(f"  trace not sent: {type(error).__name__}: {error}")
        return False


def main() -> None:
    """Send every run of the given files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.files:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        sent = sum(send(record) for record in records)
        print(f"{path.name}: {sent} of {len(records)} runs sent")


if __name__ == "__main__":
    main()
