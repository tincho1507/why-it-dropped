import json

import pytest

from why_it_dropped import ask, ollama
from why_it_dropped.agent import CODES
from why_it_dropped.documents import load_documents
from why_it_dropped.simulate import DB_PATH

ANSWER = {
    "cause_code": "route_closure",
    "evidence": ["DOC-003"],
    "discarded": [{"explanation": "Stock", "reason": "it was normal"}],
}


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
    assert ask.language_of(question) == language


def test_each_call_prints_one_line_and_returns_the_usual_result(capsys):
    documents = load_documents()
    printing, usual = ask.PrintingTools(DB_PATH, documents), ask.Tools(DB_PATH, documents)
    calls = [
        ("run_sql", {"query": "SELECT 1\n  AS one"}),
        ("search_docs", {"query": "invoice"}),
        ("read_doc", {"id": "DOC-003"}),
        ("nothing", {}),
    ]
    for name, arguments in calls:
        assert printing.call(name, arguments) == usual.call(name, arguments)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(calls)
    assert "SELECT 1 AS one" in lines[0]
    assert documents["DOC-003"].title in lines[2]


def test_the_explanation_uses_the_words_of_the_model():
    written = {"cause": "La ruta cerró.", "discarded": ["Stock: era normal"]}
    seen = []

    def chat(messages, tools, deadline):
        seen.extend(messages)
        return {"content": json.dumps(written)}, {}

    result = ask.explain("¿Por qué?", ANSWER, load_documents(), chat)
    assert result == ("La ruta cerró.", ["Stock: era normal"])
    assert "Spanish" in seen[0]["content"]


@pytest.mark.parametrize(
    "content", ["no JSON", '{"cause": "x"}', '{"cause": "x", "discarded": []}']
)
def test_a_bad_explanation_falls_back_to_the_answer(content):
    result = ask.explain("Why?", ANSWER, {}, lambda *_: ({"content": content}, {}))
    assert result == (CODES["route_closure"], ["Stock: it was normal"])


def test_a_model_failure_falls_back_to_the_answer():
    def chat(*_):
        raise ollama.OllamaError("down")

    assert ask.explain("Why?", ANSWER, {}, chat)[0] == CODES["route_closure"]


def test_a_question_leaves_no_file_behind(monkeypatch, capsys, tmp_path):
    runs = ask.DB_PATH.resolve().parents[1] / "runs"
    before = {path: path.stat().st_mtime_ns for path in runs.iterdir()}
    reply = {"role": "assistant", "content": json.dumps({**ANSWER, "discarded": []})}
    usage = {"prompt_tokens": 1, "cached_tokens": 0, "output_tokens": 1, "output_seconds": 0}
    monkeypatch.setattr(ollama, "load_model", lambda: None)
    monkeypatch.setattr(ollama, "chat", lambda *_, **__: (reply, usage))
    monkeypatch.setattr(ask.tracing, "_reachable", lambda: False)
    monkeypatch.setattr("sys.argv", ["ask", "why?"])
    ask.main()
    out = capsys.readouterr().out
    assert "DOC-003, " in out
    assert "Phoenix is not running" in out
    assert before == {path: path.stat().st_mtime_ns for path in runs.iterdir()}
