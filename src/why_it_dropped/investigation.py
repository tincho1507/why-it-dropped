"""One investigation from question to report, for the ask command and the page.

The agent is the evaluated one, unchanged. Here its conclusion is put into words and its problems
are explained. Follow-up questions are answered from the finished investigation.
"""

import json
import re
import time
import urllib.request
import uuid
from collections.abc import Callable
from functools import partial

from why_it_dropped import ollama
from why_it_dropped.agent import CODES, MAX_SECONDS, MAX_TOOL_CALLS, Chat, run_agent
from why_it_dropped.documents import Document
from why_it_dropped.grade import parse_answer
from why_it_dropped.simulate import DB_PATH, build
from why_it_dropped.tools import Tools

TAGS_URL = "http://localhost:11434/api/tags"
MODEL_SIZE = "36 GB"
WRITE_SECONDS = 120
FOLLOW_UP_SECONDS = 240
SPANISH = re.compile(
    r"[¿¡ñáéíóú]|\b(por|que|cual|como|cuando|el|la|los|las|del|en|ventas|bajaron|cayeron)\b", re.I
)
WRITER = """\
You rewrite the conclusion of an investigation for the person who asked. Write in {language}. Use \
only what the conclusion and the documents say, and do not add facts or change the cause. Do not \
mention cause codes. Answer with only this JSON object:
{{"cause": "<two to four plain sentences>", "discarded": ["<explanation>: <why it was ruled out>"]}}
Keep one item in "discarded" for each discarded explanation, in the same order."""
FOLLOW_UP = """\
You answer questions about a finished investigation at Calder Supply, a distributor of small \
appliances. Write in {language}. Use only the material below: the report, the SQL queries with \
their results, the document searches with their results, and the documents. You cannot search \
again. Do not guess or add facts. If the material does not answer the question, say what is \
missing. Answer with only this JSON object:
{{"enough": <true if the material answers the question, false if not>, "answer": "<plain text>"}}

Material:
{material}"""
FAILURES = (ollama.OllamaError, ollama.DeadlineReached, ollama.ContextFull)

OnStep = Callable[[str, str], None]


class NotReady(Exception):
    """The investigation cannot start. The message says what to do."""


class StepTools(Tools):
    """The same tools, announcing each call before it runs."""

    on_step: OnStep = staticmethod(lambda name, text: None)

    def call(self, name: str, arguments: dict) -> str:
        """Announce the call and run it."""
        self.on_step(name, step_text(name, arguments, self.documents))
        return super().call(name, arguments)


def step_text(name: str, arguments: dict, documents: dict[str, Document]) -> str:
    """Return the query of a call in one line, or the title of the document it opens."""
    value = next(iter(arguments.values()), "") if isinstance(arguments, dict) else arguments
    text = " ".join(str(value).split())
    doc = documents.get(text.upper()) if name == "read_doc" else None
    return f"{doc.id}, {doc.title}" if doc else text


def language_of(question: str) -> str:
    """Return "es" for a question in Spanish and "en" for any other."""
    return "es" if SPANISH.search(question) else "en"


def _language_name(question: str) -> str:
    return "Spanish" if language_of(question) == "es" else "English"


def _json_reply(reply: dict) -> dict:
    text = reply["content"]
    return json.loads(text[text.index("{") : text.rindex("}") + 1])


def _document_text(doc: Document) -> str:
    return f"{doc.date} {doc.title}\n{doc.body}"


def check_ready() -> None:
    """Raise NotReady if Ollama is off or the model is missing, and load the model."""
    try:
        with urllib.request.urlopen(TAGS_URL, timeout=10) as response:
            names = {model["name"] for model in json.load(response)["models"]}
    except OSError as error:
        raise NotReady(
            "Ollama is not running. Open it, or run `ollama serve`, and ask again."
        ) from error
    if ollama.MODEL not in names:
        raise NotReady(
            f"The model is missing. Download it ({MODEL_SIZE}) and ask again:"
            f" `ollama pull {ollama.MODEL}`"
        )
    try:
        ollama.load_model()
    except ollama.OllamaError as error:
        raise NotReady(f"Ollama is running but could not load the model: {error}") from error


def problem(run: dict, answer: dict | None) -> str | None:
    """Say why a run has no conclusion, or None if it has one."""
    if answer is not None:
        return None
    stop, detail = run["stop_reason"], run["stop_detail"]
    if stop == "ollama_error" and "token repeat limit" in detail:
        return (
            "Ollama cut the run because the model got stuck repeating a character (`/////`). It is"
            " a known problem and its cause is unknown. There is no conclusion. Ask again."
        )
    if stop == "ollama_error":
        return f"Ollama failed during the run, so there is no conclusion. It said: {detail}"
    return {
        "tool_limit": f"The agent used its {MAX_TOOL_CALLS} tool calls without reaching a"
        " conclusion.",
        "time_limit": f"The agent used its {MAX_SECONDS // 60} minutes without reaching a"
        " conclusion.",
        "context_limit": "The investigation no longer fits in the memory of the model, so there is"
        " no conclusion.",
    }.get(stop, "The agent finished, but its answer was not valid. There is no conclusion.")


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
        "documents": [_document_text(doc) for doc in cited],
    }
    messages = [
        {"role": "system", "content": WRITER.format(language=_language_name(question))},
        {"role": "user", "content": json.dumps(material, ensure_ascii=False)},
    ]
    try:
        reply, _ = chat(messages, [], time.monotonic() + WRITE_SECONDS)
        written = _json_reply(reply)
        cause, reasons = written["cause"], written["discarded"]
        if isinstance(cause, str) and isinstance(reasons, list) and len(reasons) == len(plain):
            return cause, [str(reason) for reason in reasons]
    except (*FAILURES, ValueError, KeyError):
        pass
    return CODES[answer["cause_code"]], plain


def make_report(
    report_id: str, question: str, run: dict, cause: str | None, discarded: list[str]
) -> dict:
    """Join a run and its conclusion in words."""
    answer = parse_answer(run["answer"]) if run["stop_reason"] == "answered" else None
    return {
        "id": report_id,
        "question": question,
        "answer": answer,
        "cause": cause,
        "discarded": discarded,
        "problem": problem(run, answer),
        "seconds": run["seconds"],
        "run": run,
    }


def investigate(
    question: str, documents: dict[str, Document], on_step: OnStep, seed: int = ollama.SEED
) -> dict:
    """Run the agent on a question and return its report. Raise NotReady if it cannot start."""
    check_ready()
    if not DB_PATH.exists():
        build(DB_PATH)
    tools = StepTools(DB_PATH, documents)
    tools.on_step = on_step
    chat = partial(ollama.chat, seed=seed)
    run = run_agent(question, tools, chat)
    answer = parse_answer(run["answer"]) if run["stop_reason"] == "answered" else None
    cause, discarded = explain(question, answer, documents, chat) if answer else (None, [])
    return make_report(uuid.uuid4().hex, question, run, cause, discarded)


def _material(report: dict, documents: dict[str, Document]) -> str:
    """Return the report, the calls with their results as the agent saw them, and the citations."""
    calls = report["run"]["tool_calls"]
    opened = {
        str(call["arguments"].get("id", "")).strip().upper()
        for call in calls
        if call["tool"] == "read_doc"
    }
    cited = [d for d in report["answer"]["evidence"] if d in documents and d not in opened]
    parts = [
        f"Question investigated: {report['question']}",
        f"Cause: {report['cause']}",
        f"Documents cited: {', '.join(report['answer']['evidence']) or 'none'}",
        "Ruled out:\n" + ("\n".join(f"- {line}" for line in report["discarded"]) or "- nothing"),
        *(
            f"{call['tool']} {json.dumps(call['arguments'], ensure_ascii=False)}\n{call['result']}"
            for call in calls
        ),
        *(f"{doc_id} {_document_text(documents[doc_id])}" for doc_id in cited),
    ]
    return "\n\n---\n\n".join(parts)


def follow_up(
    report: dict,
    earlier: list[dict],
    question: str,
    documents: dict[str, Document],
    chat: Chat = ollama.chat,
) -> dict:
    """Answer a question about a finished investigation, without searching again.

    Return the question, the answer and whether the evidence was enough. If the model fails, enough
    is None and the answer says what happened.
    """
    system = FOLLOW_UP.format(
        language=_language_name(question), material=_material(report, documents)
    )
    messages = [{"role": "system", "content": system}]
    for turn in earlier:
        if turn["enough"] is not None:
            reply = {"enough": turn["enough"], "answer": turn["answer"]}
            messages.append({"role": "user", "content": turn["question"]})
            messages.append({"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)})
    messages.append({"role": "user", "content": question})
    enough, text = None, ""
    try:
        written = _json_reply(chat(messages, [], time.monotonic() + FOLLOW_UP_SECONDS)[0])
        if isinstance(written["enough"], bool) and isinstance(written["answer"], str):
            enough, text = written["enough"], written["answer"]
    except ollama.ContextFull:
        text = "This conversation no longer fits in the memory of the model."
    except ollama.DeadlineReached:
        text = "The model took too long to answer. Ask again."
    except ollama.OllamaError as error:
        text = f"Ollama failed and there is no answer. Ask again. It said: {error}"
    except (ValueError, KeyError, TypeError):
        pass
    return {
        "question": question,
        "enough": enough,
        "answer": text or "The model did not give a valid answer. Ask again.",
    }
