"""The agent and the two controls. All three share the model, the codes and the answer format."""

import json
import time
from collections.abc import Callable
from pathlib import Path

from why_it_dropped import ollama
from why_it_dropped.tools import DOCUMENT_TOOLS, SQL_TOOL, Tools

MAX_TOOL_CALLS = 15
MAX_SECONDS = 360
CODES: dict[str, str] = json.loads(Path(__file__).with_name("cause_codes.json").read_text())

COMPANY = """\
You investigate why something happened at Calder Supply, a distributor of small appliances that \
sells in four zones: north, south, east and west. The records run from 2025-01-01 to 2026-06-30."""

AGENT_METHOD = f"""\
You have a SQLite database and a set of internal documents. The database shows what happened; the \
documents may explain why.

Work like this:
1. Confirm with SQL what changed, where and when.
2. Search the documents for explanations.
3. Discard explanations that do not match the dates, the zone or the product.
4. Follow references to other documents.
5. Answer.

Limits: {MAX_TOOL_CALLS} tool calls and {MAX_SECONDS // 60} minutes. Asking for one more call than \
that ends the case with no answer."""

SQL_METHOD = f"""\
You have a SQLite database and no documents.

Limits: {MAX_TOOL_CALLS} tool calls and {MAX_SECONDS // 60} minutes. Asking for one more call than \
that ends the case with no answer."""

SEARCH_METHOD = f"""\
You get the question and the documents that a search returned for it. You cannot search again. \
Some documents may be irrelevant. Limit: {MAX_SECONDS // 60} minutes."""

FULL_RULES = """\
How your answer is graded:
- The cause code must be correct.
- You must cite up to 3 documents that, together with the data, support the cause. A document that \
only gives context does not count.
- You may cite at most 3 documents. More than 3 counts as not solved.
- If the evidence does not establish a specific cause, the correct code is insufficient_evidence, \
and no citation is needed.
- An answer that is not valid JSON counts as not solved."""

CODE_RULES = """\
How your answer is graded:
- The cause code must be correct. Leave the evidence list empty.
- If the evidence does not establish a specific cause, the correct code is insufficient_evidence.
- An answer that is not valid JSON counts as not solved."""

ANSWER_FORMAT = """\
Finish with only this JSON object and no other text:
{"cause_code": "<code>", "evidence": ["<document id>"], \
"discarded": [{"explanation": "<short text>", "reason": "<short text>"}]}"""

Chat = Callable[[list[dict], list[dict], float], tuple[dict, dict]]


def _prompt(*parts: str) -> str:
    codes = "\n".join(f"- {code}: {meaning}" for code, meaning in CODES.items())
    return "\n\n".join([*parts, f"Cause codes:\n{codes}", ANSWER_FORMAT])


def _converse(
    system: str, user: str, specs: list[dict], tools: Tools, chat: Chat
) -> dict[str, object]:
    """Run the loop until the model answers or a limit stops it."""
    start = time.monotonic()
    deadline = start + MAX_SECONDS
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    allowed = {spec["function"]["name"] for spec in specs}
    calls: list[dict] = []
    turns: list[dict] = []
    answer, stop, detail = None, None, ""

    while stop is None:
        try:
            reply, usage = chat(messages, specs, deadline)
        except ollama.DeadlineReached:
            stop = "time_limit"
            break
        except ollama.ContextFull as error:
            stop, detail = "context_limit", str(error)
            break
        except ollama.OllamaError as error:
            stop, detail = "ollama_error", str(error)
            break
        turns.append({**usage, "elapsed_seconds": round(time.monotonic() - start, 1)})
        messages.append(reply)
        if not reply.get("tool_calls"):
            answer, stop = reply["content"], "answered"
            break
        for request in reply["tool_calls"]:
            if len(calls) == MAX_TOOL_CALLS:
                stop = "tool_limit"
                break
            name, arguments = request["function"]["name"], request["function"]["arguments"]
            result = tools.call(name, arguments) if name in allowed else f"Unknown tool: {name}"
            calls.append({"tool": name, "arguments": arguments, "result": result})
            counter = f"[tool call {len(calls)} of {MAX_TOOL_CALLS}]"
            messages.append(
                {"role": "tool", "tool_name": name, "content": f"{result}\n\n{counter}"}
            )

    return {
        "answer": answer,
        "stop_reason": stop,
        "stop_detail": detail,
        "seconds": round(time.monotonic() - start, 1),
        "prompt_tokens": sum(t["prompt_tokens"] for t in turns),
        "output_tokens": sum(t["output_tokens"] for t in turns),
        "tool_calls": calls,
        "turns": turns,
        "messages": messages,
    }


def run_agent(question: str, tools: Tools, chat: Chat = ollama.chat) -> dict[str, object]:
    """Investigate with SQL and documents."""
    system = _prompt(COMPANY, AGENT_METHOD, f"Database schema:\n{tools.schema}", FULL_RULES)
    return _converse(system, question, [SQL_TOOL, *DOCUMENT_TOOLS], tools, chat)


def run_sql_only(question: str, tools: Tools, chat: Chat = ollama.chat) -> dict[str, object]:
    """Control 1: the same loop without documents."""
    system = _prompt(COMPANY, SQL_METHOD, f"Database schema:\n{tools.schema}", CODE_RULES)
    return _converse(system, question, [SQL_TOOL], tools, chat)


def run_single_search(question: str, tools: Tools, chat: Chat = ollama.chat) -> dict[str, object]:
    """Control 2: one search with the question as written, full documents, one answer."""
    found = [doc_id for doc_id, _ in tools.search_ids(question)]
    texts = "\n\n---\n\n".join(tools.read_doc(doc_id) for doc_id in found)
    system = _prompt(COMPANY, SEARCH_METHOD, FULL_RULES)
    user = f"Question: {question}\n\nDocuments found:\n\n{texts}"
    return {**_converse(system, user, [], tools, chat), "retrieved": found}


SYSTEMS = {"agent": run_agent, "sql_only": run_sql_only, "single_search": run_single_search}
