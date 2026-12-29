"""Run and report the last test of specs/stage-2c.md.

uv run --group search python -m why_it_dropped.stage_2c {speed,same,check,reference,runs,report}
"""

import argparse
import json
import multiprocessing
import os
import subprocess
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from functools import partial
from multiprocessing.connection import Connection
from pathlib import Path
from statistics import mean

from why_it_dropped import ollama, tracing
from why_it_dropped.agent import run_agent, run_decomposed
from why_it_dropped.documents import load_documents
from why_it_dropped.grade import grade
from why_it_dropped.hybrid import HybridTools
from why_it_dropped.measure import failure_type, found_ids, load_runs, opened_ids
from why_it_dropped.replay import OUTPUT as REPLAY
from why_it_dropped.replay import RESULTS, agent_runs, saved_queries
from why_it_dropped.simulate import DB_PATH
from why_it_dropped.tools import SQL_TOOL, Tools

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "runs" / "stage-2c"
MAX_ATTEMPTS = 3  # The first try and up to two more if Ollama cuts it.
SEEDS = (1, 2, 3)
WITH_CAUSE = range(1, 9)
SYSTEMS = {"hybrid": run_agent, "decomposed": run_decomposed}


def _cases() -> dict[int, dict]:
    data = json.loads((ROOT / "answers" / "cases.json").read_text(encoding="utf-8"))
    return {case["id"]: case for case in data["cases"]}


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def plan(cases: list[int]) -> Iterator[tuple[int, int, str]]:
    """Yield seed, case and system. Both systems go together, and the first one alternates."""
    for seed in SEEDS:
        for case_id in cases:
            pair = list(SYSTEMS)
            yield from ((seed, case_id, s) for s in (pair[::-1] if (seed + case_id) % 2 else pair))


def _unload() -> None:
    body = json.dumps({"model": ollama.MODEL, "keep_alive": 0}).encode()
    request = urllib.request.Request(ollama.URL.replace("/chat", "/generate"), body)
    urllib.request.urlopen(request, timeout=60).read()
    time.sleep(5)


def _save_log(record: dict) -> str:
    """Save what Ollama logged during a run that it cut."""
    name = f"{record['system']}-case{record['case_id']}-seed{record['seed']}-try{record['attempt']}"
    path = FOLDER / f"ollama-{name}.log"
    since = f"@{int(record['started_at'])}"
    command = ["journalctl", "-u", "ollama", "--since", since, "--no-pager", "-o", "cat"]
    with path.open("w", encoding="utf-8") as file:
        subprocess.run(command, stdout=file, check=False)
    return path.name


def run_until_whole(
    system: str,
    solve: Callable[..., dict],
    case: dict,
    seed: int,
    tools: Tools,
    output: Path,
    parameters: dict,
) -> None:
    """Run a case, record every try and repeat it, on a new load, if Ollama cuts it."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        run = solve(case["question"], tools, partial(ollama.chat, seed=seed))
        record = {
            "case_id": case["id"],
            "system": system,
            "attempt": attempt,
            "model": ollama.MODEL,
            "num_ctx": ollama.NUM_CTX,
            "seed": seed,
            "temperature": parameters.get("temperature"),
            "model_parameters": parameters,
            "question": case["question"],
            "grade": grade(case, run),
            **run,
        }
        cut = run["stop_reason"] == "ollama_error"
        if cut:
            record["ollama_log"] = _save_log(record)
        with output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        tracing.send(record)
        print(
            f"{time.strftime('%H:%M')} seed {seed} case {case['id']:>2} {system:<10}"
            f" {record['grade']['reason']:<18} {run['seconds']:>6}s"
            f" {len(run['tool_calls']):>2} calls {run['output_tokens']:>6} output tokens"
            f" {run['stop_detail'][:150]}",
            flush=True,
        )
        if not cut:
            return
        _unload()
        ollama.load_model()


def _finished(records: list[dict]) -> set[tuple[int, int, str]]:
    return {
        (r["seed"], r["case_id"], r["system"])
        for r in records
        if r["stop_reason"] != "ollama_error" or r["attempt"] == MAX_ATTEMPTS
    }


def run_jobs(jobs: list[tuple[int, int, str]], output: Path) -> None:
    """Run what is still missing from the output file."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    cases, documents = _cases(), load_documents()
    plain = all(system == "agent" for _, _, system in jobs)
    tools = Tools(DB_PATH, documents) if plain else HybridTools(DB_PATH, documents)
    ollama.load_model()
    parameters = ollama.model_parameters()
    done = _finished(_read(output))
    for seed, case_id, system in jobs:
        if (seed, case_id, system) not in done:
            solve = SYSTEMS.get(system, run_agent)
            run_until_whole(system, solve, cases[case_id], seed, tools, output, parameters)
    print("END", flush=True)


def _embedding_process(pipe: Connection) -> None:
    from why_it_dropped.replay import embedding_search

    search, info = embedding_search(load_documents(), device="cpu")
    pipe.send(info)
    while query := pipe.recv():
        start = time.perf_counter()
        search(query)
        pipe.send(time.perf_counter() - start)


def _timed(messages: list[dict], length: int) -> dict:
    body = {
        "model": ollama.MODEL,
        "keep_alive": "30m",
        "messages": messages,
        "tools": [SQL_TOOL],
        "stream": False,
        "options": {
            "num_ctx": ollama.NUM_CTX,
            "seed": 1,
            "temperature": 0,
            "num_predict": length,
        },
    }
    request = urllib.request.Request(ollama.URL, json.dumps(body).encode())
    return json.load(urllib.request.urlopen(request, timeout=300))


def speed(rounds: int = 3) -> None:
    """Time the same requests with and without the embeddings, and compare the results."""
    text = "\n\n".join(doc.body for doc in list(load_documents().values())[:40])
    ollama.load_model()
    figures: dict[bool, dict[str, list[float]]] = {
        used: {"read": [], "write": [], "embed": []} for used in (False, True)
    }
    write = [{"role": "user", "content": "Describe how a distributor of small appliances works."}]
    _timed(write, 400)  # Warm up.
    context = multiprocessing.get_context("spawn")
    for number in range(2 * rounds):
        used = number % 4 in (1, 2)
        if used:
            pipe, other = context.Pipe()
            process = context.Process(target=_embedding_process, args=(other,))
            process.start()
            info = pipe.recv()
            for query in ("late lorry", "new price", "customer left", "staff rota", "broken box"):
                pipe.send(query)
                figures[used]["embed"].append(pipe.recv())
        # The number at the start keeps Ollama from using its cache.
        read = _timed([{"role": "user", "content": f"{time.time()} {text}\n\nSay yes."}], 1)
        written = _timed(write, 400)
        for name, reply, kind in (("read", read, "prompt_eval"), ("write", written, "eval")):
            count, spent = reply[f"{kind}_count"], reply[f"{kind}_duration"]
            figures[used][name].append(count / spent * 1e9)
        print(used, {k: [round(x, 2) for x in v] for k, v in figures[used].items()}, flush=True)
        if used:
            pipe.send("")
            process.join()
    result = {"embeddings": info, "seconds_per_query": mean(figures[True]["embed"])}
    for name in ("read", "write"):
        without, with_them = mean(figures[False][name]), mean(figures[True][name])
        result[name] = {
            "tokens_per_second_without": round(without, 1),
            "tokens_per_second_with": round(with_them, 1),
            "change_percent": round(100 * (with_them / without - 1), 1),
        }
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "speed.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


def same_results() -> None:
    """Compare the hybrid search on the CPU with the results saved in stage 2B."""
    saved = json.loads(REPLAY.read_text(encoding="utf-8"))["rankings"]["d. hybrid"]
    tools, cases = HybridTools(DB_PATH, load_documents()), _cases()
    now = {query: [doc_id for doc_id, _ in tools.search_ids(query)] for query in saved}
    before = {query: ranking[:RESULTS] for query, ranking in saved.items()}
    runs = agent_runs((ROOT / "runs").glob("20261229-0[23]*-agent-*.jsonl"))

    def runs_with_both(results: dict[str, list[str]]) -> int:
        found = [{d for q in saved_queries(run) for d in results[q]} for run in runs]
        keys = [set(cases[run["case_id"]]["key_docs"]) for run in runs]
        return sum(key <= ids for key, ids in zip(keys, found, strict=True))

    result = {
        "queries": len(saved),
        "with_another_order_or_documents": sum(now[q] != before[q] for q in saved),
        "with_other_documents": sum(set(now[q]) != set(before[q]) for q in saved),
        "stage_2b_runs_with_both_key_documents": {
            "gpu": runs_with_both(before),
            "cpu": runs_with_both(now),
        },
    }
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "cpu-results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


def reference() -> tuple[dict, dict]:
    """Return the corrected and the original runs of the agent with BM25, by case and seed."""
    original = {
        (run["case_id"], run["seed"]): run
        for run in load_runs(list((ROOT / "runs").glob("20261229-0[23]*-agent-*.jsonl")))
    }
    new = _read(ROOT / "runs" / "stage-2b" / "case-5-fresh-load.jsonl")
    new += _read(FOLDER / "reference.jsonl")
    # Only the runs that Ollama cut are replaced.
    return {**{(r["case_id"], r["seed"]): r for r in new}, **original}, original


def passes(reference_solved: int, solved: int, without_cause: int) -> bool:
    """Apply the rule of specs/stage-2c.md."""
    return solved >= reference_solved + 4 and without_cause >= 5


def _solved(runs: dict, cases: range) -> int:
    return sum(run["grade"]["solved"] for (case_id, _), run in runs.items() if case_id in cases)


def report() -> None:
    """Print the results by case and run, the cost, the failures and the rule."""
    cases = _cases()
    corrected, original = reference()
    groups = {"reference": corrected}
    records = _read(FOLDER / "runs.jsonl")
    for system in SYSTEMS:
        groups[system] = {
            (r["case_id"], r["seed"]): r for r in records if r["system"] == system
        }  # The last try of each run counts.
    base = _solved(corrected, WITH_CAUSE)
    print(f"original reference: {_solved(original, WITH_CAUSE)} of 24 on cases 1 to 8")
    for name, runs in groups.items():
        print(f"\n== {name}: {len(runs)} runs")
        types: Counter[str] = Counter()
        both = opened = 0
        for (case_id, seed), run in sorted(runs.items()):
            key = set(cases[case_id]["key_docs"])
            cut = run["stop_reason"] == "ollama_error"
            kind = "cut" if cut else failure_type(cases[case_id], run)
            types[kind or "solved"] += 1
            missing = ", ".join(sorted(key - found_ids(run))) or "-"
            both += bool(key) and key <= found_ids(run)
            opened += bool(key) and key <= opened_ids(run)
            print(
                f"case {case_id:>2} seed {seed} {kind or 'solved':<10} {run['grade']['reason']:<16}"
                f" {run['grade']['code'] or '-':<27} not found: {missing:<17}"
                f" {run['seconds']:>5.0f}s {run['prompt_tokens']:>6} in"
                f" {run['output_tokens']:>5} out {len(run['tool_calls']):>2} calls"
                f" try {run['attempt']}"
            )
        solved, last = _solved(runs, WITH_CAUSE), _solved(runs, range(9, 11))
        by_case = [_solved(runs, range(case_id, case_id + 1)) for case_id in cases]
        print(f"by case {by_case}; cases 1 to 8: {solved} of 24; cases 9 and 10: {last} of 6")
        print(f"both key documents found in {both} of 24, opened in {opened}; {dict(types)}")
        for field in ("seconds", "prompt_tokens", "output_tokens"):
            print(f"average {field}: {mean(run[field] for run in runs.values()):,.0f}")
        print(f"average calls: {mean(len(run['tool_calls']) for run in runs.values()):.1f}")
        if name != "reference":
            print(f"rule: {base + 4} needed, {'passes' if passes(base, solved, last) else 'fails'}")


def main() -> None:
    """Run one of the steps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("speed", "same", "check", "reference", "runs", "report"))
    step = parser.parse_args().step
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # The embeddings must not touch the GPU.
    if step == "speed":
        speed()
    elif step == "same":
        same_results()
    elif step == "check":
        run_jobs([(99, 1, system) for system in SYSTEMS], FOLDER / "check.jsonl")
    elif step == "reference":
        run_jobs([(3, 2, "agent")], FOLDER / "reference.jsonl")
    elif step == "runs":
        run_jobs(list(plan(list(_cases()))), FOLDER / "runs.jsonl")
    else:
        report()


if __name__ == "__main__":
    main()
