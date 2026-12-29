"""The page. Open it with "uv run app", or with "uv run demo" for the recorded investigations."""

import os
import re
import time

import streamlit as st

from why_it_dropped import ollama
from why_it_dropped.agent import MAX_SECONDS, MAX_TOOL_CALLS
from why_it_dropped.ask import send_trace
from why_it_dropped.demo import demo_reports
from why_it_dropped.documents import Document, load_documents
from why_it_dropped.investigation import NotReady, follow_up, investigate, step_text
from why_it_dropped.launch import DEMO_VARIABLE
from why_it_dropped.reviews import last_review, save_review

ACTIONS = {"run_sql": "Query", "search_docs": "Search", "read_doc": "Open"}
MARKDOWN = re.compile(r"([\\`*_{}\[\]<>#$~|:+.!()-])")

documents = st.cache_data(load_documents)
recorded = st.cache_data(demo_reports)


def plain(text: str) -> str:
    """Escape Markdown, so that prices and codes are shown as written."""
    return MARKDOWN.sub(r"\\\1", " ".join(text.split()))


def show_step(number: int, name: str, text: str) -> None:
    """Show one call of the agent."""
    st.markdown(f"{number}\\. **{ACTIONS.get(name, plain(name))}** {plain(text)}")


def show_steps(report: dict, docs: dict[str, Document]) -> None:
    """Show the calls of a finished investigation."""
    calls = report["run"]["tool_calls"]
    with st.expander(f"Steps ({len(calls)} of {MAX_TOOL_CALLS} allowed)"):
        for number, call in enumerate(calls, start=1):
            show_step(number, call["tool"], step_text(call["tool"], call["arguments"], docs))


def show_review(report: dict) -> None:
    """Show the decision about a report, or the buttons to make it."""
    st.subheader("Review")
    review = last_review(report["id"])
    if review:
        icon, show = ("✅", st.success) if review["decision"] == "approved" else ("⛔", st.error)
        reason = f": {plain(review['reason'])}" if review["reason"] else ""
        show(f"{review['decision'].capitalize()}{reason}", icon=icon)
        return
    st.caption("This report is a draft until you approve or reject it.")
    reason = st.text_input("Reason (required to reject)", key=f"reason-{report['id']}")
    with st.container(horizontal=True):
        approve = st.button("Approve", key="approve")
        reject = st.button("Reject", key="reject")
    if reject and not reason.strip():
        st.warning("Write a reason to reject the report.")
    elif approve or reject:
        save_review(report, "approved" if approve else "rejected", reason)
        st.rerun()


def show_report(report: dict, docs: dict[str, Document]) -> None:
    """Show the conclusion, the evidence, what was ruled out, the time and the steps."""
    st.header(plain(report["question"]))
    if report["problem"]:
        st.error(report["problem"])
        st.caption(f"Investigation time: {report['seconds']:.0f} s")
        show_steps(report, docs)
        return
    review = last_review(report["id"])
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(review["decision"].capitalize() if review else "Draft", color="gray")
        st.caption(f"Investigation time: {report['seconds']:.0f} s")
    st.subheader("Cause")
    st.markdown(plain(report["cause"]))
    st.subheader("Evidence")
    for doc_id in report["answer"]["evidence"]:
        doc = docs.get(doc_id)
        if doc is None:
            st.markdown(f"{plain(doc_id)} is not a company document.")
            continue
        with st.expander(f"{doc.id} · {doc.date} · {plain(doc.title)}"):
            st.text(doc.body)
    if not report["answer"]["evidence"]:
        st.markdown("No documents cited.")
    st.subheader("Ruled out")
    st.markdown("\n".join(f"- {plain(line)}" for line in report["discarded"]) or "Nothing.")
    show_steps(report, docs)
    show_review(report)


def ask_about(question: str) -> None:
    """Put a question in the box of new investigations."""
    st.session_state.question = question
    st.toast("The question is in the box at the top. Edit it if you need to, then investigate.")


def show_follow_ups(report: dict, docs: dict[str, Document], busy: bool) -> None:
    """Show the questions about a finished investigation and take a new one."""
    st.subheader("Follow-up questions")
    st.caption("Answered only with the evidence that this investigation found.")
    turns = st.session_state.follow_ups
    for number, turn in enumerate(turns):
        st.chat_message("user").markdown(plain(turn["question"]))
        with st.chat_message("assistant"):
            st.markdown(plain(turn["answer"]))
            if turn["enough"] is False:
                st.caption("The evidence found is not enough to answer this.")
                st.button(
                    "Use it for a new investigation",
                    key=f"new-{number}",
                    on_click=ask_about,
                    args=(turn["question"],),
                    disabled=busy,
                )
    # In a container, the box stays in its place. Otherwise the page would open at the bottom.
    question = st.container().chat_input("Ask about this investigation", disabled=busy)
    if question and question.strip():
        st.chat_message("user").markdown(plain(question))
        with st.spinner("Reading the evidence..."):
            turns.append(follow_up(report, turns, question.strip(), docs))
        st.rerun()


def run_investigation(question: str, docs: dict[str, Document]) -> None:
    """Investigate, showing each step as it happens, and keep the report."""
    start = time.monotonic()
    state = st.session_state
    state.report, state.follow_ups = None, []
    st.header(plain(question))
    with st.status("Starting", expanded=True) as status:
        st.caption(f"Up to {MAX_SECONDS // 60} minutes. Loading the model comes first.")
        steps = 0

        def on_step(name: str, text: str) -> None:
            nonlocal steps
            steps += 1
            show_step(steps, name, text)
            seconds = time.monotonic() - start
            label = f"Step {steps} of up to {MAX_TOOL_CALLS}, {seconds:.0f} s"
            status.update(label=label, expanded=True)

        try:
            state.report = investigate(question, docs, on_step)
        except NotReady as error:
            state.not_ready = str(error)
            return
        finally:
            state.pending = None
    report = state.report
    state.trace = send_trace(question, report["run"], report["answer"], ollama.SEED)


def start_investigation() -> None:
    """Keep the question, so that the page is drawn with its controls off before starting."""
    st.session_state.not_ready = None
    st.session_state.pending = st.session_state.question.strip() or None


def full_page(docs: dict[str, Document]) -> None:
    """Take a question, investigate it and show the report."""
    state = st.session_state
    for name, value in {
        "report": None, "follow_ups": [], "pending": None, "not_ready": None, "trace": None
    }.items():  # fmt: skip
        state.setdefault(name, value)
    busy = state.pending is not None
    with st.form("ask", border=False):
        st.text_input(
            "What do you want to know? In English or Spanish",
            key="question",
            placeholder="Why did sales of the E-420 fall in May 2026?",
            disabled=busy,
        )
        st.form_submit_button(
            "Investigate", type="primary", on_click=start_investigation, disabled=busy
        )
    if busy:
        run_investigation(state.pending, docs)
        st.rerun()
    if state.not_ready:
        st.error(state.not_ready)
    if state.report:
        show_report(state.report, docs)
        if state.trace:
            st.markdown(f"[Trace in Phoenix]({state.trace})")
        if not state.report["problem"]:
            show_follow_ups(state.report, docs, busy)


def demo_page(docs: dict[str, Document]) -> None:
    """Show one of the recorded investigations."""
    st.info(
        "Demo with four recorded investigations. No model is running. The conclusions were put"
        " into words by the same model after the recording."
    )
    reports = recorded()
    chosen = st.radio(
        "Recorded investigations",
        range(len(reports)),
        format_func=lambda index: f"{reports[index]['question']} ({reports[index]['label']})",
    )
    report = reports[chosen]
    if report["wrong"]:
        st.error(report["wrong"], icon="❌")
    show_report(report, docs)
    st.subheader("Follow-up questions")
    st.caption(
        "Off in the demo: the model has to read the evidence to answer them. Use the full version,"
        " with Ollama."
    )
    st.container().chat_input("Ask about this investigation", disabled=True)


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="Why it dropped", page_icon="🔎")
    st.title("Why it dropped")
    st.markdown(
        "An agent that investigates why something happened at Calder Supply, a made-up distributor"
        " of small appliances. Its records run from January 2025 to June 2026."
    )
    page = demo_page if os.environ.get(DEMO_VARIABLE) else full_page
    page(documents())


if __name__ == "__main__":
    main()
