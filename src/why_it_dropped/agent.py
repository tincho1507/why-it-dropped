"""The agent, its version with the documents in hand and the two controls.

All share the model, the codes and the answer format.
"""

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from why_it_dropped import ollama
from why_it_dropped.tools import DOCUMENT_TOOLS, EXPLANATIONS_TOOL, SQL_TOOL, Tools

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

DECOMPOSED_METHOD = f"""\
You have a SQLite database and a set of internal documents. The database shows what happened; the \
documents may explain why.

Work like this:
1. Confirm with SQL what changed, where and when.
2. Call search_explanations once, before any other use of the documents. Write five different \
explanations that could account for what you saw and, for each one, a search query in the words \
that someone at the company would use to tell it. The five searches count as 5 tool calls.
3. Search the documents for explanations.
4. Discard explanations that do not match the dates, the zone or the product.
5. Follow references to other documents.
6. Answer.

Limits: {MAX_TOOL_CALLS} tool calls and {MAX_SECONDS // 60} minutes. Asking for one more call than \
that ends the case with no answer."""

SQL_METHOD = f"""\
You have a SQLite database and no documents.

Limits: {MAX_TOOL_CALLS} tool calls and {MAX_SECONDS // 60} minutes. Asking for one more call than \
that ends the case with no answer."""

SEARCH_METHOD = f"""\
You get the question and the documents that a search returned for it. You cannot search again. \
Some documents may be irrelevant. Limit: {MAX_SECONDS // 60} minutes."""

IN_HAND_METHOD = f"""\
You have a SQLite database, and you get the question together with some internal documents. The \
database shows what happened; the documents may explain why. You cannot search for other documents.

Work like this:
1. Confirm with SQL what changed, where and when.
2. Read the documents for explanations.
3. Discard explanations that do not match the dates, the zone or the product.
4. Answer.

Limits: {MAX_TOOL_CALLS} tool calls and {MAX_SECONDS // 60} minutes. Asking for one more call than \
that ends the case with no answer."""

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

EXPLANATIONS = EXPLANATIONS_TOOL["function"]["name"]

Chat = Callable[[list[dict], list[dict], float], tuple[dict, dict]]


def _prompt(*parts: str) -> str:
    codes = "\n".join(f"- {code}: {meaning}" for code, meaning in CODES.items())
    return "\n\n".join([*parts, f"Cause codes:\n{codes}", ANSWER_FORMAT])


def _too_early(name: str, allowed: set[str], calls: list[dict]) -> str | None:
    """Keep the order of the version with explanations. Without that tool, nothing is refused."""
    if EXPLANATIONS not in allowed or name == "run_sql":
        return None
    explained = any("explanation" in call["arguments"] for call in calls)
    if name == EXPLANATIONS:
        if explained:
            return "Refused: search_explanations works only once."
        if not any(call["tool"] == "run_sql" for call in calls):
            return "Refused: confirm with SQL what changed first."
        return None
    return None if explained else "Refused: call search_explanations first."


def _converse(
    system: str, user: str, specs: list[dict], tools: Tools, chat: Chat
) -> dict[str, object]:
    """Run the loop until the model answers or a limit stops it."""
    started_at = time.time()
    start = time.monotonic()
    deadline = start + MAX_SECONDS
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    allowed = {spec["function"]["name"] for spec in specs}
    calls: list[dict] = []
    turns: list[dict] = []
    answer, stop, detail = None, None, ""

    while stop is None:
        asked = time.monotonic() - start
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
        answered = time.monotonic() - start
        turns.append(
            {
                **usage,
                "elapsed_seconds": round(answered, 1),
                "start_seconds": round(asked, 3),
                "end_seconds": round(answered, 3),
            }
        )
        messages.append(reply)
        if not reply.get("tool_calls"):
            answer, stop = reply["content"], "answered"
            break
        for request in reply["tool_calls"]:
            if len(calls) == MAX_TOOL_CALLS:
                stop = "tool_limit"
                break
            name, arguments = request["function"]["name"], request["function"]["arguments"]
            called = time.monotonic() - start
            searches: list[tuple[dict, str]] = []
            if name not in allowed:
                result = f"Unknown tool: {name}"
            elif refusal := _too_early(name, allowed, calls):
                result = refusal
            elif name == EXPLANATIONS:
                searches, result = tools.search_explanations(arguments)
            else:
                result = tools.call(name, arguments)
            if len(calls) + len(searches) > MAX_TOOL_CALLS:
                stop = "tool_limit"
                break
            # The searches made for the explanations are recorded, and counted, one by one.
            made = [("search_docs", *search) for search in searches] or [(name, arguments, result)]
            calls += [
                {
                    "tool": tool,
                    "arguments": given,
                    "result": text,
                    "turn": len(turns) - 1,
                    "start_seconds": round(called, 3),
                    "end_seconds": round(time.monotonic() - start, 3),
                }
                for tool, given, text in made
            ]
            counter = f"[tool call {len(calls)} of {MAX_TOOL_CALLS}]"
            messages.append(
                {"role": "tool", "tool_name": name, "content": f"{result}\n\n{counter}"}
            )

    return {
        "answer": answer,
        "stop_reason": stop,
        "stop_detail": detail,
        "started_at": started_at,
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


def run_decomposed(question: str, tools: Tools, chat: Chat = ollama.chat) -> dict[str, object]:
    """Investigate with SQL and documents, starting the search from five explanations."""
    system = _prompt(COMPANY, DECOMPOSED_METHOD, f"Database schema:\n{tools.schema}", FULL_RULES)
    specs = [SQL_TOOL, EXPLANATIONS_TOOL, *DOCUMENT_TOOLS]
    return _converse(system, question, specs, tools, chat)


def run_in_hand(
    question: str, tools: Tools, chat: Chat = ollama.chat, doc_ids: Sequence[str] = ()
) -> dict[str, object]:
    """Investigate with SQL and the documents given at the start, in the order given."""
    texts = "\n\n---\n\n".join(tools.read_doc(doc_id) for doc_id in doc_ids)
    system = _prompt(COMPANY, IN_HAND_METHOD, f"Database schema:\n{tools.schema}", FULL_RULES)
    user = f"Question: {question}\n\nDocuments:\n\n{texts}"
    return {**_converse(system, user, [SQL_TOOL], tools, chat), "in_hand": list(doc_ids)}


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


SYSTEMS = {
    "agent": run_agent,
    "in_hand": run_in_hand,
    "sql_only": run_sql_only,
    "single_search": run_single_search,
}
