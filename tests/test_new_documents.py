"""The documents added in stage 2: well formed, true to the calendar and to the database."""

import csv
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from why_it_dropped.documents import DOCS_DIR
from why_it_dropped.reports import render, template_rows

ANSWERS = Path(__file__).resolve().parents[1] / "answers"
TYPES = {"email", "minutes", "contract", "complaint", "policy", "news"}
# Values that join two key documents, and names that would work as a second link.
LINKS = r"4471|pl-31|lt-2507|rc-[57]\b|mh-118|vx-55|harland|valdera|meridian|brandt"
DECIMAL = re.compile(r"\d[\d,]*\.\d\d\b")


@pytest.fixture(scope="module")
def calendar():
    with (ANSWERS / "calendar.csv").open(encoding="utf-8", newline="") as file:
        return {row["id"]: row for row in csv.DictReader(file)}


@pytest.fixture(scope="module")
def figures():
    return json.loads((ANSWERS / "figures.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def people():
    with (ANSWERS / "people.csv").open(encoding="utf-8", newline="") as file:
        return {row["name"]: row for row in csv.DictReader(file)}


def works_on(person, day):
    return (person["from"] or "2025-01-01") <= day <= (person["to"] or "2026-06-30")


def number(text):
    return float(text.replace(",", ""))


def test_calendar_has_the_planned_groups(calendar):
    assert sorted(calendar) == [f"DOC-{n:03}" for n in range(61, 501)]
    groups = Counter(row["group"] for row in calendar.values())
    assert groups == {"similar": 120, "ordinary": 320}
    per_case = Counter(row["case"] for row in calendar.values() if row["case"])
    assert per_case == {str(case_id): 12 for case_id in range(1, 11)}
    assert sum(bool(row["template"]) for row in calendar.values()) <= 100
    assert all(bool(row["case"]) == bool(row["differs"]) for row in calendar.values())
    for row in calendar.values():
        assert "2025-01-01" <= row["date"] <= "2026-06-30"
        assert date.fromisoformat(row["date"]).weekday() < 5


def test_documents_follow_the_calendar(new_docs, calendar):
    for doc in new_docs.values():
        row = calendar[doc.id]
        assert (doc.date, doc.type) == (row["date"], row["type"]), doc.id
        assert doc.type in TYPES
        assert doc.title and 0 < len(doc.body.split()) <= 250, doc.id


def test_no_new_document_holds_a_link(new_docs):
    pattern = re.compile(LINKS)
    assert not [d.id for d in new_docs.values() if pattern.search(f"{d.title} {d.body}".lower())]


def test_figures_match_the_database(new_docs, figures, db):
    for figure in figures:
        doc = new_docs[figure["doc_id"]]
        text = figure["text"]
        assert re.search(rf"(?<![\d.,]){re.escape(text)}(?![\d])", f"{doc.title} {doc.body}"), (
            figure
        )
        assert number(text) == pytest.approx(db.execute(figure["sql"]).fetchone()[0]), figure


def test_every_price_is_checked(new_docs, figures):
    """A number with cents is a price or a cost, so it needs a query behind it."""
    checked = {(figure["doc_id"], figure["text"]) for figure in figures}
    found = {
        (doc.id, text)
        for doc in new_docs.values()
        for text in DECIMAL.findall(f"{doc.title} {doc.body}")
    }
    assert found <= checked


def test_people_only_act_while_they_work_there(docs, calendar, people):
    """Nobody writes, receives, attends or signs before joining or after leaving."""
    acting = re.compile(
        r"^>* ?(?:From|To|Present|On the call|Signed for [^:]+): (.*)$", re.MULTILINE
    )
    for doc in docs.values():
        lines = " ; ".join(acting.findall(doc.body))
        if doc.id in calendar:
            lines += " ; " + calendar[doc.id]["people"]
        for name, person in people.items():
            first, last = name.split()
            if name in lines or f"{first[0]}. {last}" in lines:
                assert works_on(person, doc.date), (doc.id, name)


def test_nobody_is_mentioned_before_joining(docs, people):
    for name, person in people.items():
        for doc in docs.values():
            if person["from"] and doc.date < person["from"]:
                assert not re.search(rf"\b{name.split()[0]}\b", doc.body), (doc.id, name)


def test_calder_authors_are_in_the_register(new_docs, people):
    author = re.compile(
        r"^From: ([A-Z]\w+ [A-Z]\w+), (?:Finance|Sales|Pricing|Purchasing|Operations|Marketing|Web"
        r" shop|Customer service|Staff office|IT desk|(?:\w+ )?[Ww]arehouse|Calder Supply)$",
        re.MULTILINE,
    )
    for doc in new_docs.values():
        assert set(author.findall(doc.body)) <= set(people), doc.id


def test_south_handover_agrees_with_case_6(docs, people):
    """DOC-057, a false lead of case 6, says Bill retired before Christmas after nineteen years."""
    note = " ".join(docs["DOC-057"].body.split())
    assert "Bill retired before Christmas after nineteen years" in note
    assert "Rosa ran nights there for four years" in note
    assert people["Bill Tasker"]["to"] == "2025-12-12"
    assert docs["DOC-172"].date == "2025-12-12"
    assert not people["Rosa Delgado"]["from"]


def test_few_documents_dismiss_themselves_or_joke(calendar):
    similar = [row for row in calendar.values() if row["group"] == "similar"]
    assert sum(row["says_harmless"] == "yes" for row in similar) <= len(similar) / 3
    assert sum(row["humour"] == "yes" for row in calendar.values()) <= len(calendar) / 10


def test_template_reports_match_the_database(db):
    for row in template_rows():
        path = DOCS_DIR / f"{row['id']}.md"
        assert path.read_text(encoding="utf-8") == render(row, db), row["id"]


def test_ids_are_unique_and_complete(docs):
    files = sorted(DOCS_DIR.glob("*.md"))
    ids = [re.search(r"^id: (.*)$", path.read_text(encoding="utf-8"), re.M)[1] for path in files]
    assert ids == [path.stem for path in files] == [f"DOC-{n:03}" for n in range(1, 501)]
    assert len(docs) == 500


def test_customers_are_only_tied_to_products_they_buy(new_docs, calendar, db):
    """DOC-188 is the exception: a shop that does not stock the D-050 asks for a sample."""
    bought = set(
        db.execute("SELECT DISTINCT name, product_id FROM sales JOIN customers USING (customer_id)")
    )
    names = {row[0] for row in db.execute("SELECT name FROM customers")}
    wrong = {
        doc.id
        for doc in new_docs.values()
        if doc.type == "complaint"
        or calendar[doc.id]["people"].split("; ")[0] in names
        or doc.id == "DOC-188"
        for name in names
        if name in doc.body
        for product in re.findall(r"\b[A-F]-\d{3}\b", doc.body)
        if (name, product) not in bought
    }
    assert wrong == {"DOC-188"}


QUIET = [
    # case, zones, first day, last day, product pattern
    (1, "north", "2026-02-15", "2026-04-05", None),
    (2, "south", "2025-10-15", "2025-12-05", None),
    (3, "east", "2026-01-05", "2026-03-05", None),
    (4, "west", "2025-07-15", "2025-09-10", r"c-310"),
    (6, "north", "2025-12-28", "2026-02-05", None),
    (7, None, "2025-05-20", "2025-08-05", r"d-050"),
    (8, None, "2026-02-10", "2026-06-30", r"e-420"),
    (9, "west", "2025-08-15", "2025-12-31", r"f-0\d\d|\birons?\b|steamer"),
    (10, "east", "2026-03-20", "2026-05-10", r"a-200|\bblenders?\b"),
]
# Read one by one in the review of the 440 documents.
QUIET_REVIEWED = {
    1: {"DOC-072"},
    2: {"DOC-270"},
    3: {"DOC-450"},
    4: {"DOC-428", "DOC-491"},
    6: {"DOC-241", "DOC-381"},
    7: set(),
    8: set(),
    9: {"DOC-299", "DOC-328", "DOC-336"},
    10: {"DOC-244", "DOC-292", "DOC-369", "DOC-400"},
}


@pytest.mark.parametrize(("case_id", "zone", "first", "last", "product"), QUIET)
def test_quiet_windows_hold_only_reviewed_documents(
    new_docs, calendar, case_id, zone, first, last, product
):
    limits = {9: ("2025-09-15", "2025-11-10")}  # The zone of case 9 has a shorter window.
    start, end = limits.get(case_id, (first, last))
    found = set()
    for doc in new_docs.values():
        row = calendar[doc.id]
        if row["template"]:
            continue
        in_zone = start <= doc.date <= end and zone and row["zone"] == zone
        text = f"{doc.title} {doc.body}".lower()
        if in_zone or (first <= doc.date <= last and product and re.search(product, text)):
            found.add(doc.id)
    assert found == QUIET_REVIEWED[case_id]


def test_new_documents_hold_no_cause_code(new_docs, codes):
    for doc in new_docs.values():
        text = re.sub(r"[_\-\s]+", " ", f"{doc.title} {doc.body}".lower())
        assert not [code for code in codes if code.replace("_", " ") in text], doc.id
