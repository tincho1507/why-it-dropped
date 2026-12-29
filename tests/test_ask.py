import json

from why_it_dropped import ask, investigation, ollama
from why_it_dropped.simulate import DB_PATH

ANSWER = {"cause_code": "route_closure", "evidence": ["DOC-003"], "discarded": []}


def test_a_question_leaves_no_file_behind(monkeypatch, capsys):
    runs = DB_PATH.resolve().parents[1] / "runs"
    before = {path: path.stat().st_mtime_ns for path in runs.iterdir()}
    reply = {"role": "assistant", "content": json.dumps(ANSWER)}
    usage = {"prompt_tokens": 1, "cached_tokens": 0, "output_tokens": 1, "output_seconds": 0}
    monkeypatch.setattr(investigation, "check_ready", lambda: None)
    monkeypatch.setattr(ollama, "chat", lambda *_, **__: (reply, usage))
    monkeypatch.setattr(ask.tracing, "_reachable", lambda: False)
    monkeypatch.setattr("sys.argv", ["ask", "why?"])
    ask.main()
    out = capsys.readouterr().out
    assert "DOC-003, " in out
    assert "Phoenix is not running" in out
    assert before == {path: path.stat().st_mtime_ns for path in runs.iterdir()}


def test_a_problem_is_told_in_plain_words(monkeypatch, capsys):
    def aborted(*_, **__):
        raise ollama.OllamaError("prediction aborted, token repeat limit reached")

    monkeypatch.setattr(investigation, "check_ready", lambda: None)
    monkeypatch.setattr(ollama, "chat", aborted)
    monkeypatch.setattr(ask.tracing, "_reachable", lambda: False)
    monkeypatch.setattr("sys.argv", ["ask", "why?"])
    ask.main()
    assert "/////" in capsys.readouterr().out


def test_a_long_step_takes_one_line(capsys):
    ask.print_step(1, "query", "x" * 500)
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and len(out) < 130
