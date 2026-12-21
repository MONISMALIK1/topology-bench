"""Run every (task, topology, repeat) combination and write one JSONL record per run."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from topobench import topologies
from topobench.answers import is_correct
from topobench.models import Model, Tracer
from topobench.pricing import cost_usd
from topobench.tasks import Task

MAX_ERROR_CHARS = 300


@dataclass
class RunSummary:
    records: list[dict[str, Any]] = field(default_factory=list)
    skipped: int = 0
    spent_usd: float = 0.0


def plan_jobs(tasks: list[Task], topology_names: list[str], repeats: int) -> list[tuple[int, Task, str]]:
    """Ordered repeat -> task -> topology, so a cost cap cuts every topology evenly."""
    return [(r, t, name) for r in range(repeats) for t in tasks for name in topology_names]


def run_one(model: Model, task: Task, topology, prices: tuple[float, float] | None) -> dict[str, Any]:
    tracer = Tracer(model)
    started = time.perf_counter()
    error = None
    try:
        outcome = topology.run(task.prompt, tracer)
    except Exception as exc:  # any failure is a recorded failed run, never a crash or a dropped run
        outcome = topologies.Outcome(None, ["error"])
        error = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
    wall = time.perf_counter() - started
    return {
        "topology": topology.name,
        "task_id": task.id,
        "family": task.family,
        "difficulty": task.difficulty,
        "correct": is_correct(outcome.answer, task.answer, task.kind),
        "answer": outcome.answer,
        "expected": task.answer,
        "calls": tracer.calls,
        "input_tokens": tracer.input_tokens,
        "output_tokens": tracer.output_tokens,
        "cost_usd": None if prices is None else round(cost_usd(tracer.input_tokens, tracer.output_tokens, prices), 8),
        "wall_s": round(wall, 4),
        "stop_reasons": tracer.stop_reasons,
        "refused": "refusal" in tracer.stop_reasons,
        "error": error,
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
) -> RunSummary:
    if repeats < 1 or concurrency < 1:
        raise ValueError("repeats and concurrency must be at least 1")
    if max_cost is not None and prices is None:
        raise ValueError("--max-cost needs prices for the model (pass --price-in and --price-out)")
    built = {n: topologies.build(n, max_tokens=max_tokens, **(topology_options or {})) for n in topology_names}
    summary = RunSummary()
    lock = threading.Lock()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w") as out:
        def job(item: tuple[int, Task, str]) -> None:
            repeat, task, name = item
            with lock:
                if max_cost is not None and summary.spent_usd >= max_cost:
                    summary.skipped += 1
                    return
            record = {**(meta or {}), "repeat": repeat, **run_one(model, task, built[name], prices)}
            with lock:
                summary.spent_usd += record["cost_usd"] or 0.0
                summary.records.append(record)
                out.write(json.dumps(record) + "\n")
                out.flush()

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(job, plan_jobs(tasks, topology_names, repeats)))
    return summary
