import io
import json
import urllib.error

import pytest

from why_it_dropped import investigation, ollama
from why_it_dropped.agent import CODES, MAX_TOOL_CALLS
from why_it_dropped.tools import Tools

ANSWER = {
    "cause_code": "route_closure",
    "evidence": ["DOC-003"],
    "discarded": [{"explanation": "Stock", "reason": "it was normal"}],
}
USAGE = {"prompt_tokens": 1, "cached_tokens": 0, "output_tokens": 1, "output_seconds": 0}


@pytest.fixture
def report():
    calls = [
        {"tool": "run_sql", "arguments": {"query": "SELECT 7"}, "result": "seven rows"},
        {"tool": "search_docs", "arguments": {"query": "bridge"}, "result": "DOC-039 | excerpt"},
    ]
    run = {
        "answer": json.dumps(ANSWER),
        "stop_reason": "answered",
        "stop_detail": "",
        "seconds": 12.0,
        "tool_calls": calls,
    }
    return investigation.make_report("r1", "Why?", run, "A road closed.", ["Stock: normal"])


def saying(content, seen=None):
    def chat(messages, tools, deadline):
        if seen is not None:
            seen.append((messages, tools))
        return {"role": "assistant", "content": content}, USAGE

    return chat


@pytest.mark.parametrize(
    ("question", "language"),
    [
        ("why did A-200 sales drop in the North in March 2026?", "en"),
        ("Why did margin fall in December 2025 if sales did not drop?", "en"),
        ("¿Por qué cayó el margen en diciembre?", "es"),
        ("por que bajaron las ventas de la A-200 en el norte", "es"),
    ],
)
def test_the_language_follows_the_question(question, language):
    assert investigation.language_of(question) == language


def test_each_call_is_announced_and_returns_the_usual_result(db_path, docs):
    steps = []
    announced, usual = investigation.StepTools(db_path, docs), Tools(db_path, docs)
    announced.on_step = lambda name, text: steps.append((name, text))
    calls = [
        ("run_sql", {"query": "SELECT 1\n  AS one"}),
        ("search_docs", {"query": "invoice"}),
        ("read_doc", {"id": "DOC-003"}),
        ("nothing", {}),
    ]
    for name, arguments in calls:
        assert announced.call(name, arguments) == usual.call(name, arguments)
    assert [name for name, _ in steps] == [name for name, _ in calls]
    assert steps[0][1] == "SELECT 1 AS one"
    assert docs["DOC-003"].title in steps[2][1]


def test_the_explanation_uses_the_words_of_the_model(docs):
    written = {"cause": "La ruta cerró.", "discarded": ["Stock: era normal"]}
    seen = []
    result = investigation.explain("¿Por qué?", ANSWER, docs, saying(json.dumps(written), seen))
    assert result == ("La ruta cerró.", ["Stock: era normal"])
    assert "Spanish" in seen[0][0][0]["content"]


@pytest.mark.parametrize(
    "content", ["no JSON", '{"cause": "x"}', '{"cause": "x", "discarded": []}']
)
def test_a_bad_explanation_falls_back_to_the_answer(content):
    result = investigation.explain("Why?", ANSWER, {}, saying(content))
    assert result == (CODES["route_closure"], ["Stock: it was normal"])


def test_a_model_failure_falls_back_to_the_answer():
    def chat(*_):
        raise ollama.OllamaError("down")

    assert investigation.explain("Why?", ANSWER, {}, chat)[0] == CODES["route_closure"]


def test_ollama_off_has_its_own_message(monkeypatch):
    def refuse(*_, **__):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(investigation.urllib.request, "urlopen", refuse)
    with pytest.raises(investigation.NotReady, match="Ollama is not running"):
        investigation.check_ready()


def test_a_missing_model_says_how_to_get_it(monkeypatch):
    tags = json.dumps({"models": [{"name": "other:1b"}]}).encode()
    monkeypatch.setattr(investigation.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(tags))
    with pytest.raises(investigation.NotReady, match=f"ollama pull {ollama.MODEL}"):
        investigation.check_ready()


def test_a_model_that_does_not_load_has_its_own_message(monkeypatch):
    def fail():
        raise ollama.OllamaError("out of memory")

    tags = json.dumps({"models": [{"name": ollama.MODEL}]}).encode()
    monkeypatch.setattr(investigation.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(tags))
    monkeypatch.setattr(ollama, "load_model", fail)
    with pytest.raises(investigation.NotReady, match="out of memory"):
        investigation.check_ready()


@pytest.mark.parametrize(
    ("stop", "detail", "words"),
    [
        ("ollama_error", "prediction aborted, token repeat limit reached", "/////"),
        ("ollama_error", "connection reset", "connection reset"),
        ("tool_limit", "", f"{MAX_TOOL_CALLS} tool calls"),
        ("time_limit", "", "6 minutes"),
        ("context_limit", "", "no longer fits"),
        ("answered", "", "not valid"),
    ],
)
def test_every_way_of_failing_is_explained(stop, detail, words):
    assert words in investigation.problem({"stop_reason": stop, "stop_detail": detail}, None)


def test_an_investigation_joins_the_run_and_its_conclusion(monkeypatch, db_path, docs):
    monkeypatch.setattr(investigation, "check_ready", lambda: None)
    monkeypatch.setattr(investigation, "DB_PATH", db_path)
    reply = {"role": "assistant", "content": json.dumps(ANSWER)}
    monkeypatch.setattr(ollama, "chat", lambda *_, **__: (reply, USAGE))
    report = investigation.investigate("Why?", docs, lambda *_: None)
    assert report["answer"]["evidence"] == ["DOC-003"]
    assert report["cause"] == CODES["route_closure"]
    assert report["problem"] is None


def test_a_follow_up_gets_the_evidence_and_no_tools(report, docs):
    seen = []
    chat = saying('{"enough": true, "answer": "Seven."}', seen)
    earlier = [
        {"question": "First?", "enough": True, "answer": "Yes."},
        {"question": "Broken?", "enough": None, "answer": "It failed."},
    ]
    turn = investigation.follow_up(report, earlier, "How many?", docs, chat)
    assert turn == {"question": "How many?", "enough": True, "answer": "Seven."}
    messages, tools = seen[0]
    assert tools == []
    for text in ("A road closed.", "SELECT 7", "seven rows", "DOC-039 | excerpt"):
        assert text in messages[0]["content"]
    assert docs["DOC-003"].body in messages[0]["content"], "cited, though it was never opened"
    assert docs["DOC-039"].body not in messages[0]["content"], "the agent saw only an excerpt"
    assert [m["content"] for m in messages if m["role"] == "user"] == ["First?", "How many?"]


def test_a_follow_up_says_when_the_evidence_is_not_enough(report, docs):
    chat = saying('{"enough": false, "answer": "No data on that."}')
    assert investigation.follow_up(report, [], "And 2024?", docs, chat)["enough"] is False


@pytest.mark.parametrize("content", ["no JSON", '{"answer": "x"}', '{"enough": "yes"}', "{}"])
def test_a_bad_follow_up_is_not_shown_as_an_answer(content, report, docs):
    turn = investigation.follow_up(report, [], "Why?", docs, saying(content))
    assert turn["enough"] is None and "Ask again" in turn["answer"]


@pytest.mark.parametrize(
    "error", [ollama.OllamaError("x"), ollama.DeadlineReached(), ollama.ContextFull("x")]
)
def test_a_follow_up_survives_a_model_failure(error, report, docs):
    def chat(*_):
        raise error

    turn = investigation.follow_up(report, [], "Why?", docs, chat)
    assert turn["enough"] is None and turn["answer"]
