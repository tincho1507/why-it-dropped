"""Documents must be well formed, consistent with each case and free of cause codes."""

import json
import re

import pytest

STOPWORDS = {"why", "did", "of", "the", "in", "if", "not", "every"}
TYPES = {"email", "minutes", "contract", "complaint", "policy", "news"}

# case: (first and last day on which a key document may be dated)
KEY_DATES = {
    1: ("2026-02-20", "2026-04-15"),
    2: ("2025-11-03", "2025-11-30"),
    3: ("2026-01-12", "2026-02-10"),
    4: ("2025-08-01", "2025-09-10"),
    5: ("2025-11-01", "2025-12-01"),
    6: ("2026-01-06", "2026-01-31"),
    7: ("2025-06-01", "2025-07-10"),
    8: ("2026-02-01", "2026-05-01"),
}


def words(text):
    return set(re.findall(r"[a-z0-9]+(?:-[0-9]+)?", text.lower()))


def test_sixty_well_formed_documents(docs):
    assert sorted(docs) == [f"DOC-{n:03}" for n in range(1, 61)]
    for doc in docs.values():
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
    # DOC-014 explains case 1 and is the false lead of case 10.
    assert {doc_id for doc_id in cited if cited.count(doc_id) > 1} == {"DOC-014"}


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
        (1, ["DOC-012", "DOC-037"]),
        (3, ["DOC-018"]),
        (5, ["DOC-031", "DOC-052"]),
        (6, ["DOC-003", "DOC-039"]),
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


def test_false_leads_do_not_fit(docs, cases):
    promo = lead(docs, cases, 1).body
    assert "from April 6" in promo and "limited to" in promo and "in the north" in promo
    inflation = words(lead(docs, cases, 2).body)
    assert not inflation & {"b-110", "south", "toaster", "toasters", "calder"}
    claim = lead(docs, cases, 3)
    assert claim.date < "2025-11-01" and "November 6" in claim.body and "Closed." in claim.body
    drip = words(lead(docs, cases, 4).body)
    assert "c-301" in drip and "c-310" not in drip
    assert "smallest accounts" in " ".join(lead(docs, cases, 5).body.split())
    crew = words(lead(docs, cases, 6).body)
    assert "south" in crew and "north" not in crew
    raise_ = lead(docs, cases, 7)
    assert raise_.date > "2025-07-08" and "from August 1" in raise_.body
    other = words(lead(docs, cases, 8).body)
    assert "e-402" in other and "e-420" not in other
    assert "I haven't looked at any figures" in lead(docs, cases, 9).body
    story = words(lead(docs, cases, 10).body)
    assert "north" in story and "east" not in story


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


def test_case_10_no_document_suggests_a_cause_for_the_east(docs):
    """Every spring 2026 document that mentions the A-200 or the east is a known, harmless one."""
    pattern = re.compile(r"\beast\b|\ba-200\b|blender|eastbrook|ashby|milburn|sayer|dunmore")
    found = {
        d.id
        for d in docs.values()
        if d.date >= "2026-02-01" and pattern.search(f"{d.title} {d.body}".lower())
    }
    # Promotion (north), audit sticker, Tamsin confirmation, sourcing note, account of the north.
    assert found == {"DOC-021", "DOC-044", "DOC-049", "DOC-006", "DOC-014"}
    assert "hasn't missed one this year" in " ".join(docs["DOC-006"].body.split())


def test_case_9_only_the_guess_mentions_it(docs):
    pattern = re.compile(r"f-015|\birons?\b|steamer")
    found = {
        d.id
        for d in docs.values()
        if "2025-08-15" <= d.date <= "2025-12-31" and pattern.search(f"{d.title} {d.body}".lower())
    }
    assert found == {"DOC-025", "DOC-047"}
