"""The two commands that open the page: "uv run demo" and "uv run app"."""

import os
import sys
from pathlib import Path

from streamlit.web import cli

DEMO_VARIABLE = "WHY_IT_DROPPED_DEMO"
PAGE = Path(__file__).with_name("page.py")
OPTIONS = [
    "--server.address=127.0.0.1",
    "--server.showEmailPrompt=false",
    "--browser.gatherUsageStats=false",
    "--client.toolbarMode=viewer",
]


def _open() -> None:
    # Options written after the command, such as --server.port=8600, go to Streamlit.
    cli.main(["run", str(PAGE), *OPTIONS, *sys.argv[1:]])


def demo() -> None:
    """Open the page with the recorded investigations. No model is needed."""
    os.environ[DEMO_VARIABLE] = "1"
    _open()


def app() -> None:
    """Open the full version, which needs Ollama."""
    os.environ.pop(DEMO_VARIABLE, None)
    _open()
