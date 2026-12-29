"""Ask the agent a question from the terminal: uv run ask "why did A-200 sales drop in March 2026?".

It runs the same agent as the evaluations, with the same documents and limits. Nothing is written to
runs/, and the traces go to a Phoenix project of their own.
"""

import argparse
import json
import re
import sys
import time
from collections.abc import Sequence
from functools import partial

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult

from why_it_dropped import ollama, tracing
from why_it_dropped.agent import CODES, MAX_TOOL_CALLS, Chat, run_agent
from why_it_dropped.documents import Document, load_documents
from why_it_dropped.grade import parse_answer
from why_it_dropped.simulate import DB_PATH
from why_it_dropped.tools import Tools

PROJECT = "why-it-dropped-ask"
WRITE_SECONDS = 120
LINE_WIDTH = 110
SPANISH = re.compile(
    r"[¿¡ñáéíóú]|\b(por|que|cual|como|cuando|el|la|los|las|del|en|ventas|bajaron|cayeron)\b", re.I
)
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
WRITER = """\
You rewrite the conclusion of an investigation for the person who asked. Write in {language}. Use \
only what the conclusion and the documents say, and do not add facts or change the cause. Do not \
mention cause codes. Answer with only this JSON object:
{{"cause": "<two to four plain sentences>", "discarded": ["<explanation>: <why it was ruled out>"]}}
Keep one item in "discarded" for each discarded explanation, in the same order."""


def language_of(question: str) -> str:
    """Return "es" for a question in Spanish and "en" for any other."""
    return "es" if SPANISH.search(question) else "en"


class PrintingTools(Tools):
    """The same tools, printing one line for each call."""

    labels = LABELS["en"]
    calls = 0

    def call(self, name: str, arguments: dict) -> str:
        """Print the call and run it."""
        self.calls += 1
        value = next(iter(arguments.values()), "") if isinstance(arguments, dict) else arguments
        text = " ".join(str(value).split())
        doc = self.documents.get(text.upper()) if name == "read_doc" else None
        if doc:
            text = f"{doc.id}, {doc.title}"
        if len(text) > LINE_WIDTH:
            text = text[: LINE_WIDTH - 3] + "..."
        print(
            f"{self.calls:>2}/{MAX_TOOL_CALLS} {self.labels.get(name, name):<9} {text}", flush=True
        )
        return super().call(name, arguments)


def explain(
    question: str, answer: dict, documents: dict[str, Document], chat: Chat
) -> tuple[str, list[str]]:
    """Put the agent's conclusion into words, in the language of the question.

    This is one more model call, after the agent has finished. If it fails, the text is the meaning
    of the cause code and the discarded explanations as the agent wrote them.
    """
    discarded = answer.get("discarded")
    items = [item for item in discarded if item] if isinstance(discarded, list) else []
    plain = [
        f"{item.get('explanation', '')}: {item.get('reason', '')}"
        if isinstance(item, dict)
        else str(item)
        for item in items
    ]
    cited = [documents[doc_id] for doc_id in answer["evidence"] if doc_id in documents]
    material = {
        "question": question,
        "cause": CODES[answer["cause_code"]],
        "discarded": plain,
        "documents": [f"{doc.date} {doc.title}\n{doc.body}" for doc in cited],
    }
    language = "Spanish" if language_of(question) == "es" else "English"
    messages = [
        {"role": "system", "content": WRITER.format(language=language)},
        {"role": "user", "content": json.dumps(material, ensure_ascii=False)},
    ]
    try:
        reply, _ = chat(messages, [], time.monotonic() + WRITE_SECONDS)
        text = reply["content"]
        written = json.loads(text[text.index("{") : text.rindex("}") + 1])
        cause, reasons = written["cause"], written["discarded"]
        if isinstance(cause, str) and isinstance(reasons, list) and len(reasons) == len(plain):
            return cause, [str(reason) for reason in reasons]
    except (ollama.OllamaError, ollama.DeadlineReached, ollama.ContextFull, ValueError, KeyError):
        pass
    return CODES[answer["cause_code"]], plain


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
    if not DB_PATH.exists():
        sys.exit("The database is missing. Build it: uv run python -m why_it_dropped.simulate")
    documents = load_documents()
    tools = PrintingTools(DB_PATH, documents)
    tools.labels = labels
    chat = partial(ollama.chat, seed=args.seed)
    try:
        ollama.load_model()
    except ollama.OllamaError as error:
        sys.exit(f"Ollama: {error}")

    run = run_agent(args.question, tools, chat)
    answer = parse_answer(run["answer"]) if run["stop_reason"] == "answered" else None
    if answer is None:
        print(f"\n{labels['no_answer']} ({run['stop_reason']}). {run['stop_detail']}".rstrip())
    else:
        cause, discarded = explain(args.question, answer, documents, chat)
        print(f"\n{labels['cause']}: {cause}\n\n{labels['evidence']}:")
        for doc_id in answer["evidence"]:
            doc = documents.get(doc_id)
            print(f"- {doc_id}, {f'{doc.title}, {doc.date}' if doc else labels['unknown']}")
        if not answer["evidence"]:
            print(f"- {labels['none']}")
        print(f"\n{labels['discarded']}:")
        for line in discarded or [labels["none"]]:
            print(f"- {line}")
    link = send_trace(args.question, run, answer, args.seed)
    print(f"\n{labels['trace']}: {link or labels['no_trace']}")


if __name__ == "__main__":
    main()
