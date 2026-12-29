import json
import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from why_it_dropped import demo, investigation, ollama, page, reviews
from why_it_dropped.grade import grade
from why_it_dropped.launch import DEMO_VARIABLE

ANSWER = {"cause_code": "route_closure", "evidence": ["DOC-003"], "discarded": []}
USAGE = {"prompt_tokens": 1, "cached_tokens": 0, "output_tokens": 1, "output_seconds": 0}


@pytest.fixture(autouse=True)
def reviews_file(monkeypatch, tmp_path):
    path = tmp_path / "reviews.jsonl"
    monkeypatch.setattr(reviews, "REVIEWS", path)
    return path


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("the demo used the network")

    monkeypatch.setattr("urllib.request.urlopen", refuse)


def opened(monkeypatch, demo_mode):
    if demo_mode:
        monkeypatch.setenv(DEMO_VARIABLE, "1")
    else:
        monkeypatch.delenv(DEMO_VARIABLE, raising=False)
    at = AppTest.from_file(str(Path(page.__file__)), default_timeout=30).run()
    assert not at.exception
    return at


def texts(at):
    kinds = (at.markdown, at.caption, at.error, at.info, at.success, at.warning, at.text)
    return "\n".join(str(item.value) for kind in kinds for item in kind).replace("\\", "")


def test_the_demo_shows_the_four_records_as_they_were_graded(cases):
    results = []
    for report in demo.demo_reports():
        run = report["run"]
        assert grade(cases[run["case_id"]], run) == run["grade"]
        assert run["system"] == "agent"
        assert report["cause"]
        results.append((run["grade"]["code"], run["grade"]["solved"], bool(report["wrong"])))
    assert sum(solved and code != "insufficient_evidence" for code, solved, _ in results) == 2
    assert sum(solved and code == "insufficient_evidence" for code, solved, _ in results) == 1
    assert [wrong for _, solved, wrong in results if not solved] == [True]
    assert not any(wrong for _, solved, wrong in results if solved)


@pytest.mark.usefixtures("no_network")
def test_every_recorded_investigation_opens(monkeypatch, docs):
    at = opened(monkeypatch, demo_mode=True)
    for index, report in enumerate(demo.demo_reports()):
        at.radio[0].set_value(index).run()
        assert not at.exception
        shown = texts(at)
        assert " ".join(report["cause"].split()) in shown
        assert f"{report['seconds']:.0f} s" in shown
        for doc_id in report["answer"]["evidence"]:
            assert docs[doc_id].body in [item.value for item in at.text]
        assert ("Wrong answer" in shown) == bool(report["wrong"])
        assert "Off in the demo" in shown
        assert at.chat_input[0].disabled


def test_the_demo_does_not_load_the_libraries_of_the_experiments():
    code = (
        "import sys, why_it_dropped.page, why_it_dropped.launch;"
        "print([m for m in ('torch', 'transformers', 'sentence_transformers') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_a_rejection_needs_a_reason_and_is_saved(monkeypatch, reviews_file):
    at = opened(monkeypatch, demo_mode=True)
    at.button(key="reject").click().run()
    assert "Write a reason" in texts(at)
    assert not reviews_file.exists()
    at.text_input[0].set_value("Wrong supplier").run()
    at.button(key="reject").click().run()
    assert "Rejected: Wrong supplier" in texts(at)
    saved = json.loads(reviews_file.read_text())
    assert (saved["decision"], saved["reason"]) == ("rejected", "Wrong supplier")
    at.radio[0].set_value(1).run()
    assert "This report is a draft" in texts(at), "the others are still drafts"


def test_a_report_can_be_approved(monkeypatch, reviews_file):
    at = opened(monkeypatch, demo_mode=True)
    at.button(key="approve").click().run()
    assert "Approved" in texts(at)
    assert json.loads(reviews_file.read_text())["decision"] == "approved"


def test_the_full_page_says_when_ollama_is_off(monkeypatch):
    def off():
        raise investigation.NotReady("Ollama is not running.")

    monkeypatch.setattr(investigation, "check_ready", off)
    at = opened(monkeypatch, demo_mode=False)
    at.text_input[0].set_value("Why?")
    at.button[0].click().run()
    assert not at.exception
    assert "Ollama is not running." in texts(at)
    assert not at.text_input[0].disabled


def test_a_question_goes_from_start_to_follow_up(monkeypatch, db_path):
    replies = [
        {"tool_calls": [{"function": {"name": "read_doc", "arguments": {"id": "DOC-003"}}}]},
        {"content": json.dumps(ANSWER)},
        {"content": json.dumps({"cause": "The $5 road_closed.", "discarded": []})},
        {"content": json.dumps({"enough": False, "answer": "It does not say."})},
    ]

    def chat(*_, **__):
        return {"role": "assistant", "content": "", **replies.pop(0)}, USAGE

    monkeypatch.setattr(investigation, "check_ready", lambda: None)
    monkeypatch.setattr(investigation, "DB_PATH", db_path)
    monkeypatch.setattr(ollama, "chat", chat)
    monkeypatch.setattr(investigation.follow_up, "__defaults__", (chat,))
    monkeypatch.setattr("why_it_dropped.tracing._reachable", lambda: False)
    at = opened(monkeypatch, demo_mode=False)
    at.text_input[0].set_value("Why did sales fall?")
    at.button[0].click().run()
    assert not at.exception
    assert "The $5 road_closed." in texts(at)
    assert "This report is a draft" in texts(at)
    at.chat_input[0].set_value("And in 2024?").run()
    assert not at.exception
    assert "not enough" in texts(at)
    at.button(key="new-0").click().run()
    assert at.text_input[0].value == "And in 2024?"


def test_reviews_reject_bad_decisions():
    report = demo.demo_reports()[0]
    with pytest.raises(ValueError, match="unknown decision"):
        reviews.save_review(report, "maybe", "")
    with pytest.raises(ValueError, match="needs a reason"):
        reviews.save_review(report, "rejected", "  ")
    assert reviews.last_review(report["id"]) is None
