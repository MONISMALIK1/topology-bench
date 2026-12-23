"""Run every (task, topology, repeat) combination and write one JSONL record per run.

Work is scheduled in groups: one group is one (repeat, task) with every topology. The
cost cap is checked before a group starts, so a capped run leaves all topologies with
the same tasks. Inside a group the topology order is shuffled with a seed, so no
topology always runs first or last.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from topobench import topologies
from topobench.answers import is_correct, same_answer
from topobench.models import FATAL_ERRORS, Model, Tracer, error_kind
from topobench.pricing import cost_usd
from topobench.tasks import Task

MAX_ERROR_CHARS = 300


@dataclass
class RunSummary:
    records: list[dict[str, Any]] = field(default_factory=list)
    skipped: int = 0
    spent_usd: float = 0.0
    fatal_error: str | None = None


def plan_groups(tasks: list[Task], topology_names: list[str], repeats: int, seed: int = 0) -> list[tuple[int, Task, list[str]]]:
    """(repeat, task, topologies in a seeded random order), ordered repeat then task."""
    groups = []
    for r in range(repeats):
        for t in tasks:
            order = list(topology_names)
            random.Random(f"{seed}:{r}:{t.id}").shuffle(order)
            groups.append((r, t, order))
    return groups


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def run_one(model: Model, task: Task, topology, prices: tuple[float, float] | None) -> dict[str, Any]:
    tracer = Tracer(model)
    started = time.perf_counter()
    error = error_type = None
    try:
        outcome = topology.run(task.prompt, tracer, same=same_answer(task.kind))
    except Exception as exc:  # any failure is a recorded failed run, never a crash or a dropped run
        outcome = topologies.Outcome(None, ["error"])
        error = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
        error_type = error_kind(exc)
    wall = time.perf_counter() - started
    return {
        "topology": topology.name,
        "task_id": task.id,
        "prompt_sha256": prompt_hash(task.prompt),
        "family": task.family,
        "difficulty": task.difficulty,
        "correct": is_correct(outcome.answer, task.answer, task.kind),
        "answer": outcome.answer,
        "expected": task.answer,
        "calls": tracer.calls,
        "failed_calls": tracer.failed_calls,
        "input_tokens": tracer.input_tokens,
        "output_tokens": tracer.output_tokens,
        "cost_usd": None if prices is None else round(cost_usd(tracer.input_tokens, tracer.output_tokens, prices), 8),
        "wall_s": round(wall, 4),
        "stop_reasons": tracer.stop_reasons,
        "refused": "refusal" in tracer.stop_reasons,
        "error": error,
        "error_type": error_type,
        "notes": outcome.notes,
    }


def run_benchmark(
    model: Model,
    tasks: list[Task],
    topology_names: list[str],
    out_path: Path,
    *,
    repeats: int = 1,
    concurrency: int = 4,
    max_cost: float | None = None,
    prices: tuple[float, float] | None = None,
    max_tokens: int = 8000,
    topology_options: dict[str, int] | None = None,
    meta: dict[str, Any] | None = None,
    seed: int = 0,
    overwrite: bool = False,
) -> RunSummary:
    if repeats < 1 or concurrency < 1:
        raise ValueError("repeats and concurrency must be at least 1")
    if not tasks or not topology_names:
        raise ValueError("nothing to run: no tasks or no topologies")
    if max_cost is not None and prices is None:
        raise ValueError("--max-cost needs prices for the model (pass --price-in and --price-out)")
    if out_path.exists() and not overwrite:
        raise ValueError(f"{out_path} already exists; choose another --out or pass --force to overwrite it")
    built = {n: topologies.build(n, max_tokens=max_tokens, **(topology_options or {})) for n in topology_names}
    summary = RunSummary()
    lock = threading.Lock()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w") as out:
        def group(item: tuple[int, Task, list[str]]) -> None:
            repeat, task, order = item
            with lock:
                stop = summary.fatal_error is not None or (max_cost is not None and summary.spent_usd >= max_cost)
                if stop:
                    summary.skipped += len(order)
                    return
            for done, name in enumerate(order):  # one task's topologies run one after another
                with lock:
                    if summary.fatal_error is not None:
                        summary.skipped += len(order) - done
                        return
                record = {**(meta or {}), "repeat": repeat, **run_one(model, task, built[name], prices)}
                with lock:  # written as soon as it exists, so a killed run loses nothing it paid for
                    summary.spent_usd += record["cost_usd"] or 0.0
                    summary.records.append(record)
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    if summary.fatal_error is None and record["error"] and record["error"].split(":")[0] in FATAL_ERRORS:
                        summary.fatal_error = record["error"]

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(group, plan_groups(tasks, topology_names, repeats, seed)))
    return summary
