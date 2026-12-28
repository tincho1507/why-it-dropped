import sqlite3

import pytest

from why_it_dropped.tools import Tools


@pytest.fixture(scope="module")
def tools(db_path, docs):
    return Tools(db_path, docs)


def test_sql_returns_rows_and_caps_them(tools):
    assert tools.run_sql("SELECT COUNT(*) AS n FROM products") == "n\n12"
    lines = tools.run_sql("SELECT sale_id FROM sales").splitlines()
    assert len(lines) == 52 and "first 50 rows" in lines[-1]
    assert "(no rows)" in tools.run_sql("SELECT * FROM products WHERE product_id = 'Z'")
    assert tools.run_sql("WITH t AS (SELECT 1 AS a) SELECT a FROM t") == "a\n1"


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM sales",
        "DROP TABLE sales",
        "CREATE TABLE x (a)",
        "PRAGMA writable_schema = 1",
        "SELECT 1; DELETE FROM sales",
        "SELEC 1",
        "",
    ],
)
def test_sql_rejects_everything_but_reads(tools, query):
    assert tools.run_sql(query).startswith("SQL error")
    assert tools.run_sql("SELECT COUNT(*) FROM customers").endswith("40")


def test_sql_cannot_open_other_files(tools, tmp_path):
    other = tmp_path / "other.db"
    with sqlite3.connect(other) as connection:
        connection.execute("CREATE TABLE secret (a)")
    assert "not authorized" in tools.run_sql(f"ATTACH DATABASE '{other}' AS other")


def test_search_returns_five_short_results(tools):
    text = tools.search_docs("Brightwell trucks")
    heads = [line for line in text.splitlines() if line.startswith("DOC-")]
    excerpts = [line for line in text.splitlines() if line.startswith("  ")]
    assert len(heads) == len(excerpts) == 5
    assert all(head.count(" | ") == 3 for head in heads)
    assert all(len(excerpt.split()) <= 42 for excerpt in excerpts)


def test_search_survives_odd_queries(tools):
    assert tools.search_docs('"unbalanced AND (NEAR *') != ""
    assert tools.search_docs("???") == "No documents match."
    assert tools.search_docs("zzzzz") == "No documents match."


def test_search_keeps_product_codes_together(tools, docs):
    for doc_id, _ in tools.search_ids("E-402"):
        assert "E-402" in docs[doc_id].title + docs[doc_id].body


def test_read_doc_takes_ids_only(tools):
    assert tools.read_doc("DOC-037").startswith("DOC-037 | 2026-03-02 | email")
    for bad in ("../../answers/cases.json", "answers/cases.json", "DOC-999"):
        assert tools.read_doc(bad).startswith("Unknown document id")


def test_bad_calls_come_back_as_text(tools):
    assert tools.call("open_file", {}).startswith("Unknown tool")
    assert tools.call("read_doc", {"path": "x"}).startswith("Bad arguments")
    assert tools.call("read_doc", {"id": 7}).startswith("Bad arguments")
