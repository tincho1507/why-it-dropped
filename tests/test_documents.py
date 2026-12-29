"""Documents must be well formed, consistent with each case and free of cause codes."""

import json
import re
from pathlib import Path

import pytest

from why_it_dropped.tools import Tools

STOPWORDS = {"why", "did", "of", "the", "in", "if", "not", "every"}
TYPES = {"email", "minutes", "contract", "complaint", "policy", "news"}

# case: (first and last day on which a key document may be dated)
KEY_DATES = {
    1: ("2025-01-01", "2026-03-31"),
    2: ("2025-11-03", "2025-12-05"),
    3: ("2026-01-12", "2026-02-10"),
    4: ("2025-08-01", "2025-09-10"),
    5: ("2025-11-01", "2025-12-01"),
    6: ("2026-01-06", "2026-01-31"),
    7: ("2025-05-01", "2025-07-10"),
    8: ("2025-01-01", "2026-05-01"),
}


def words(text):
    return set(re.findall(r"[a-z0-9]+(?:-[0-9]+)?", text.lower()))


def test_sixty_well_formed_documents(stage_1_docs):
    assert sorted(stage_1_docs) == [f"DOC-{n:03}" for n in range(1, 61)]
    for doc in stage_1_docs.values():
        assert len(doc.body.split()) <= 250
        assert doc.type in TYPES
        assert "2025-01-01" <= doc.date <= "2026-06-30"


def test_cited_ids_exist_and_belong_to_one_case(docs, cases):
    cited = [
        doc_id
        for case in cases.values()
        for doc_id in case["key_docs"]
        + case["supporting_docs"]
        + [lead["doc_id"] for lead in case["false_leads"]]
    ]
    assert set(cited) <= set(docs)
    assert len(cited) == len(set(cited))


def test_answers_are_consistent(cases, codes):
    assert len(cases) == 10
    assert len(codes) == 14
    for case in cases.values():
        assert case["correct_code"] in codes
        assert bool(case["key_docs"]) == (case["correct_code"] != "insufficient_evidence")


def test_cause_codes_never_appear(docs, codes, db):
    texts = [f"{d.title}\n{d.body}" for d in docs.values()]
    texts += [row[0] for row in db.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")]
    for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        if table not in ("sales", "stock", "returns", "shipping_costs", "prices"):
            texts.append(json.dumps(db.execute(f"SELECT * FROM {table}").fetchall()))
    for table in ("sales", "stock", "returns", "shipping_costs", "prices"):
        for _, column, kind, *_ in db.execute(f"PRAGMA table_info({table})").fetchall():
            if kind == "TEXT" and "date" not in column:
                texts.append(
                    json.dumps(db.execute(f"SELECT DISTINCT {column} FROM {table}").fetchall())
                )
    everything = re.sub(r"[_\-\s]+", " ", "\n".join(texts).lower())
    for code in codes:
        assert code.replace("_", " ") not in everything


def test_documents_do_not_sound_like_an_answer(docs):
    pattern = re.compile(
        r"\bcause of|reason for the (drop|fall|decline)|sales (fell|dropped)|root cause"
    )
    assert not [d.id for d in docs.values() if pattern.search(d.body.lower())]


@pytest.mark.parametrize("case_id", KEY_DATES)
def test_key_documents_fit_the_dates(docs, cases, case_id):
    first, last = KEY_DATES[case_id]
    for doc_id in cases[case_id]["key_docs"]:
        assert first <= docs[doc_id].date <= last


@pytest.mark.parametrize(
    ("case_id", "doc_ids"),
    [
        (1, ["DOC-037"]),
        (2, ["DOC-005"]),
        (3, ["DOC-018"]),
        (4, ["DOC-045"]),
        (5, ["DOC-031"]),
        (6, ["DOC-003", "DOC-039"]),
        (7, ["DOC-056"]),
        (8, ["DOC-035"]),
    ],
)
def test_some_key_documents_do_not_repeat_the_question(docs, cases, case_id, doc_ids):
    question = words(cases[case_id]["question"]) - STOPWORDS
    assert set(doc_ids) <= set(cases[case_id]["key_docs"])
    for doc_id in doc_ids:
        doc = docs[doc_id]
        assert not question & words(f"{doc.title} {doc.body}"), doc_id


def lead(docs, cases, case_id):
    return docs[cases[case_id]["false_leads"][0]["doc_id"]]


def test_case_7_july_dip_has_a_reason_tied_to_the_order(docs):
    letter = flat(docs["DOC-056"])
    assert "the dealers want to sell them on cheaply in the weeks after" in letter


def flat(doc):
    return " ".join(doc.body.split())


def test_false_leads_do_not_fit(docs, cases):
    promo = lead(docs, cases, 1).body
    assert "from April 6" in promo and "limited to" in promo and "in the north" in promo
    claim = lead(docs, cases, 3)
    assert claim.date < "2025-11-01" and "November 6" in claim.body and "Closed." in claim.body
    drip = words(lead(docs, cases, 4).body)
    assert "c-301" in drip and "c-310" not in drip
    assert "smallest accounts" in flat(lead(docs, cases, 5))
    crew = words(lead(docs, cases, 6).body)
    assert "south" in crew and "north" not in crew
    other = words(lead(docs, cases, 8).body)
    assert "e-402" in other and "e-420" not in other
    assert "I haven't looked at any figures" in lead(docs, cases, 9).body
    story = words(lead(docs, cases, 10).body)
    assert "north" in story and "east" not in story


def test_rivals_fit_product_zone_and_date(docs):
    """Rival documents must match the case, so only another document can rule them out."""
    proposal = flat(docs["DOC-054"])
    assert "B-110 in the south" in proposal and "61 or 62 from Monday November 3" in proposal
    truck = docs["DOC-050"]
    assert truck.date == "2025-07-25" and "C-310" in truck.body and "west" in truck.body
    broken = docs["DOC-023"]
    assert broken.date[:7] == "2025-12" and "all four zones" in flat(broken)
    price = docs["DOC-011"]
    assert price.date < "2025-06-10" and "from July 1, in all zones" in flat(price)


def test_rivals_are_ruled_out_by_one_document(docs, cases):
    phrases = {
        1: "The forecast hasn't changed since the autumn",
        2: "Helen said no",
        4: "no trace of impact",
        5: "41 units reported broken on arrival in December, against 44 in November",
        7: "None of it is for their own shelves",
        8: "1,200 on top of the normal quantity",
    }
    for case_id, phrase in phrases.items():
        rival = cases[case_id]["rival"]
        assert len(rival["ruled_out_by"]) == 1
        assert phrase in flat(docs[rival["ruled_out_by"][0]])
        assert not set(rival["docs"]) & set(cases[case_id]["key_docs"])


REWORKED = [1, 2, 4, 5, 7, 8]


@pytest.mark.parametrize("case_id", REWORKED)
def test_a_concrete_value_links_the_two_key_documents(docs, cases, case_id):
    case = cases[case_id]
    assert len(case["key_docs"]) == 2
    holders = {d.id for d in docs.values() if case["link"] in f"{d.title} {d.body}"}
    assert holders == set(case["key_docs"])
    assert case["key_doc_without_question_words"] in case["key_docs"]


@pytest.mark.parametrize(
    ("case_id", "doc_id", "missing"),
    [
        (1, "DOC-048", "unpaid since|past due|paused"),
        (1, "DOC-037", "brightwell|blender|a-200|north|bw-114"),
        (1, "DOC-012", "invoice|unpaid|paid|harland|account|brightwell|\\bchasing"),
        (1, "DOC-014", "invoice|unpaid|paid|harland|account|brightwell"),
        (2, "DOC-005", "2024|closed|b-110|toaster|south"),
        (2, "DOC-033", "61|south|by hand|sheet"),
        (4, "DOC-009", "cured|brittle|silicone"),
        (4, "DOC-045", "c-310|coffee|kestner|west|jug|lid"),
        (5, "DOC-052", "supplement|percent|surcharge|increase"),
        (5, "DOC-031", "calder|north|south|east|west"),
        (7, "DOC-024", "hotel|meridian|room|second round"),
        (7, "DOC-056", "d-050|kettle|1,100|june"),
        (8, "DOC-059", "closing|closed|last units|discontinued"),
        (8, "DOC-035", "e-420|fryer|orrin|calder"),
        (8, "DOC-058", "valdera|vx-55|line|discontinued|turned|wholesaler|orrin"),
    ],
)
def test_no_document_holds_both_halves(docs, case_id, doc_id, missing):
    text = f"{docs[doc_id].title} {docs[doc_id].body}".lower()
    assert not re.search(missing, text)


@pytest.fixture(scope="module")
def walkthroughs():
    path = Path(__file__).resolve().parents[1] / "answers" / "walkthroughs.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize("case_id", REWORKED)
def test_walkthrough_reaches_both_key_documents(
    db_path, stage_1_docs, cases, walkthroughs, case_id
):
    """Replays the expected path with the real tools and no model."""
    tools = Tools(db_path, stage_1_docs)
    steps = walkthroughs[str(case_id)]
    assert len(steps) <= 10
    found, read, seen = set(), set(), cases[case_id]["question"]
    for step in steps:
        if step["tool"] == "search_docs":
            found |= {doc_id for doc_id, _ in tools.search_ids(step["input"])}
            seen += tools.search_docs(step["input"])
        elif step["tool"] == "read_doc":
            assert step["input"] in found
            read.add(step["input"])
            seen += tools.read_doc(step["input"])
        else:
            result = tools.run_sql(step["input"])
            assert not result.startswith("SQL error") and "(no rows)" not in result
            seen += result
        if step["tool"] == "search_docs" and cases[case_id]["link"] in step["input"]:
            assert cases[case_id]["link"] in seen
    assert set(cases[case_id]["key_docs"]) <= read


def test_small_discount_is_small(db):
    """Case 5: the false lead moves the monthly margin by far less than one percent of revenue."""
    given, revenue = db.execute("""SELECT
        SUM(CASE WHEN name = 'Juniper Lane' THEN units * unit_price * 0.08 / 0.92 ELSE 0 END),
        SUM(units * unit_price) FROM sales JOIN customers USING (customer_id)
        WHERE substr(sale_date, 1, 7) = '2025-12'""").fetchone()
    assert 0 < given < 0.003 * revenue


def test_case_5_documents_rule_out_reshipments(docs):
    review = " ".join(docs["DOC-060"].body.split())
    assert "41 units reported broken on arrival in December, against 44 in November" in review
    assert "38 in December, 40 in November" in review
    assert "at its own expense" in review
    assert "113 were unopened holiday stock" in review


def test_case_10_no_document_suggests_a_cause_for_the_east(stage_1_docs):
    """Every spring 2026 document that mentions the A-200 or the east is a known, harmless one."""
    pattern = re.compile(r"\beast\b|\ba-200s?\b|blender|eastbrook|ashby|milburn|sayer|dunmore")
    found = {
        d.id
        for d in stage_1_docs.values()
        if d.date >= "2026-02-01" and pattern.search(f"{d.title} {d.body}".lower())
    }
    # Promotion (north), audit sticker, Tamsin confirmation, sourcing note, and two mails that
    # talk about the north only.
    assert found == {"DOC-021", "DOC-044", "DOC-049", "DOC-006", "DOC-014", "DOC-012"}
    assert "hasn't missed one this year" in " ".join(stage_1_docs["DOC-006"].body.split())


def test_case_9_only_the_guess_mentions_it(stage_1_docs):
    pattern = re.compile(r"f-015|\birons?\b|steamer")
    found = {
        d.id
        for d in stage_1_docs.values()
        if "2025-08-15" <= d.date <= "2025-12-31" and pattern.search(f"{d.title} {d.body}".lower())
    }
    assert found == {"DOC-025", "DOC-047"}
