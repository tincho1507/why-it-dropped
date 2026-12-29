"""Run a system on some cases and append each run to a JSONL file."""

import argparse
import json
import random
from datetime import datetime
from functools import partial
from pathlib import Path

from why_it_dropped import ollama, tracing
from why_it_dropped.agent import SYSTEMS
from why_it_dropped.documents import load_documents
from why_it_dropped.grade import grade
from why_it_dropped.simulate import DB_PATH
from why_it_dropped.tools import Tools

ROOT = Path(__file__).resolve().parents[2]
MAX_ATTEMPTS = 2  # A case is repeated only when Ollama itself fails.


def documents_in_hand(case: dict, seed: int) -> list[str]:
    """Return the key documents plus the ones that rule out the rival, shuffled."""
    ids = sorted({*case["key_docs"], *case.get("rival", {}).get("ruled_out_by", [])})
    random.Random(f"{case['id']}-{seed}").shuffle(ids)
    return ids


def main() -> None:
    """Parse the arguments, run the cases one by one and print a line for each."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--cases", type=int, nargs="*", help="case ids (default: all)")
    parser.add_argument("--seed", type=int, default=ollama.SEED)
    args = parser.parse_args()

    cases = json.loads((ROOT / "answers" / "cases.json").read_text())["cases"]
    started = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = ROOT / "runs" / f"{started}-{args.system}-seed{args.seed}.jsonl"
    output.parent.mkdir(exist_ok=True)
    tools = Tools(DB_PATH, load_documents())
    ollama.load_model()
    parameters = ollama.model_parameters()

    for case in cases:
        if args.cases and case["id"] not in args.cases:
            continue
        system = SYSTEMS[args.system]
        if args.system == "in_hand":
            if not case["key_docs"]:
                continue  # Cases 9 and 10 have no documents to hand over.
            system = partial(system, doc_ids=documents_in_hand(case, args.seed))
        for attempt in range(1, MAX_ATTEMPTS + 1):
            run = system(case["question"], tools, partial(ollama.chat, seed=args.seed))
            verdict = grade(case, run)
            record = {
                "case_id": case["id"],
                "system": args.system,
                "attempt": attempt,
                "model": ollama.MODEL,
                "num_ctx": ollama.NUM_CTX,
                "seed": args.seed,
                "temperature": parameters.get("temperature"),
                "model_parameters": parameters,
                "question": case["question"],
                "grade": verdict,
                **run,
            }
            with output.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            tracing.send(record)  # After the record is on disk, and it never raises.
            print(
                f"case {case['id']:>2} {verdict['reason']:<20} {run['seconds']:>6}s"
                f" {len(run['tool_calls']):>2} calls {run['output_tokens']:>6} output tokens",
                flush=True,
            )
            if run["stop_reason"] != "ollama_error":
                break
    print(output.relative_to(ROOT))


if __name__ == "__main__":
    main()
