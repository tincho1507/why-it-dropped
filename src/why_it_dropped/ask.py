"""Ask the agent a question from the terminal: uv run ask "why did A-200 sales drop in March 2026?".

It runs the same agent as the evaluations, with the same documents and limits. Nothing is written to
runs/, and the traces go to a Phoenix project of their own.
"""

import argparse
import sys
from collections.abc import Sequence
from itertools import count

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult

from why_it_dropped import ollama, tracing
from why_it_dropped.agent import MAX_TOOL_CALLS
from why_it_dropped.documents import load_documents
from why_it_dropped.investigation import NotReady, investigate, language_of

PROJECT = "why-it-dropped-ask"
LINE_WIDTH = 110
LABELS = {
    "en": {
        "run_sql": "query",
        "search_docs": "search",
        "read_doc": "open",
        "cause": "Cause",
        "evidence": "Evidence",
        "discarded": "Ruled out",
        "none": "none",
        "trace": "Trace",
        "no_trace": "not sent, Phoenix is not running (start it with scripts/phoenix.sh)",
        "no_answer": "The agent stopped without a valid answer",
        "unknown": "not a company document",
    },
    "es": {
        "run_sql": "consulta",
        "search_docs": "búsqueda",
        "read_doc": "abre",
        "cause": "Causa",
        "evidence": "Pruebas",
        "discarded": "Descartado",
        "none": "nada",
        "trace": "Traza",
        "no_trace": "no se envió, Phoenix está apagado (se prende con scripts/phoenix.sh)",
        "no_answer": "El agente terminó sin una respuesta válida",
        "unknown": "no es un documento de la empresa",
    },
}


def print_step(number: int, label: str, text: str) -> None:
    """Print one call in one line."""
    if len(text) > LINE_WIDTH:
        text = text[: LINE_WIDTH - 3] + "..."
    print(f"{number:>2}/{MAX_TOOL_CALLS} {label:<9} {text}", flush=True)


class _KeepTraceId(OTLPSpanExporter):
    """Send the spans as usual and remember the id of their trace."""

    trace_id = ""

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.trace_id = format(spans[0].context.trace_id, "032x")
        return super().export(spans)


def send_trace(question: str, run: dict, answer: dict | None, seed: int) -> str | None:
    """Send the run to its own Phoenix project and return the link, or None if it is off."""
    if not tracing._reachable():
        return None
    tracing.PROJECT = PROJECT
    exporter = _KeepTraceId(
        endpoint=f"{tracing.PHOENIX}/v1/traces", timeout=tracing.TIMEOUT_SECONDS
    )
    record = {
        "case_id": "ask",
        "system": "agent",
        "attempt": 1,
        "model": ollama.MODEL,
        "num_ctx": ollama.NUM_CTX,
        "seed": seed,
        "model_parameters": {},
        "question": question,
        "grade": {
            "reason": "not graded",
            "code": answer and answer["cause_code"],
            "solved": answer is not None,
        },
        **run,
    }
    if not tracing.send(record, exporter) or not exporter.trace_id:
        return None
    return f"{tracing.PHOENIX}/redirects/traces/{exporter.trace_id}"


def main() -> None:
    """Investigate one question and print the steps and the conclusion."""
    parser = argparse.ArgumentParser(prog="ask", description=__doc__)
    parser.add_argument("question", help="in English or Spanish")
    parser.add_argument("--seed", type=int, default=ollama.SEED)
    args = parser.parse_args()
    labels = LABELS[language_of(args.question)]
    documents = load_documents()
    numbers = count(1)

    def on_step(name: str, text: str) -> None:
        print_step(next(numbers), labels.get(name, name), text)

    try:
        report = investigate(args.question, documents, on_step, args.seed)
    except NotReady as error:
        sys.exit(str(error))
    answer = report["answer"]
    if answer is None:
        print(f"\n{labels['no_answer']}. {report['problem']}")
    else:
        print(f"\n{labels['cause']}: {report['cause']}\n\n{labels['evidence']}:")
        for doc_id in answer["evidence"]:
            doc = documents.get(doc_id)
            print(f"- {doc_id}, {f'{doc.title}, {doc.date}' if doc else labels['unknown']}")
        if not answer["evidence"]:
            print(f"- {labels['none']}")
        print(f"\n{labels['discarded']}:")
        for line in report["discarded"] or [labels["none"]]:
            print(f"- {line}")
    link = send_trace(args.question, report["run"], answer, args.seed)
    print(f"\n{labels['trace']}: {link or labels['no_trace']}")


if __name__ == "__main__":
    main()
