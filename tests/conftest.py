import json
import sqlite3
from pathlib import Path

import pytest

from why_it_dropped.documents import load_documents
from why_it_dropped.simulate import build

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "calder.db"
    build(path)
    return path


@pytest.fixture(scope="session")
def db(db_path):
    connection = sqlite3.connect(db_path)
    yield connection
    connection.close()


@pytest.fixture(scope="session")
def docs():
    return load_documents()


@pytest.fixture(scope="session")
def stage_1_docs(docs):
    """The 60 frozen documents. Checks that list every match in the collection use only these."""
    return {doc_id: doc for doc_id, doc in docs.items() if doc_id <= "DOC-060"}


@pytest.fixture(scope="session")
def new_docs(docs):
    return {doc_id: doc for doc_id, doc in docs.items() if doc_id > "DOC-060"}


@pytest.fixture(scope="session")
def cases():
    data = json.loads((ROOT / "answers" / "cases.json").read_text())
    return {case["id"]: case for case in data["cases"]}


@pytest.fixture(scope="session")
def codes():
    return json.loads((ROOT / "src" / "why_it_dropped" / "cause_codes.json").read_text())
