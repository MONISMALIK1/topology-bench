"""Turn JSONL run records into comparison tables.

Intervals: Wilson intervals. With repeats, runs of the same task are not independent,
so the interval treats each task as one trial (successes = sum of per-task success rates).

The "vs single" column is a paired test on the tasks both topologies ran: an exact
sign test (McNemar) when each task ran once, and a sign-flip permutation test on the
per-task differences when tasks were repeated.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

Z_95 = 1.959964
EXACT_PERMUTATION_LIMIT = 16  # up to 2**16 sign assignments are enumerated exactly
PERMUTATION_SAMPLES = 20000
Record = dict[str, Any]


def wilson_interval(successes: float, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a proportion. (0, 0) when n is 0."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test (McNemar's exact test) on the tasks where results differ."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def sign_flip_p(diffs: list[float], seed: int = 0) -> float:
    """Two-sided sign-flip permutation test that the mean paired difference is 0.

    Exact for up to EXACT_PERMUTATION_LIMIT non-zero differences, Monte Carlo beyond."""
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    if not nonzero:
        return 1.0
    if all(abs(abs(d) - 1) < 1e-12 for d in nonzero):
        return sign_test_p(sum(d > 0 for d in nonzero), sum(d < 0 for d in nonzero))
    observed = abs(sum(nonzero)) - 1e-9
    if len(nonzero) <= EXACT_PERMUTATION_LIMIT:
        signs = itertools.product((1, -1), repeat=len(nonzero))
        hits = sum(abs(sum(s * d for s, d in zip(sign, nonzero))) >= observed for sign in signs)
        return hits / 2 ** len(nonzero)
    rng = random.Random(seed)
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in nonzero)) >= observed
               for _ in range(PERMUTATION_SAMPLES))
    return (hits + 1) / (PERMUTATION_SAMPLES + 1)


def group_by(records: Iterable[Record], key: Callable[[Record], Any]) -> dict[Any, list[Record]]:
    groups: dict[Any, list[Record]] = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    return groups


def task_key(record: Record) -> str:
    """Tasks are identified by their prompt hash when present, so equal ids with different prompts never pool."""
    return record.get("prompt_sha256") or record["task_id"]


def per_task_success(rows: list[Record]) -> dict[str, float]:
    return {task: sum(bool(r["correct"]) for r in rs) / len(rs) for task, rs in group_by(rows, task_key).items()}


def load_records(path: Path) -> list[Record]:
    records = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: not valid JSON ({exc.msg})") from exc
    return records


SETUP_KEYS = ("model", "effort", "seed", "per_family", "difficulties", "families", "tasks_file",
              "max_tokens", "debate_rounds", "max_subtasks")


def _check_single_setup(records: list[Record]) -> None:
    for key in SETUP_KEYS:
        values = {json.dumps(r.get(key)) for r in records}
        if len(values) > 1:
            raise ValueError(f"results mix several values of {key!r} ({', '.join(sorted(values))}); "
                             "report each setup separately")


def summarise(records: list[Record]) -> dict[str, dict[str, Any]]:
    _check_single_setup(records)
    by_topology = group_by(records, lambda r: r["topology"])
    baseline = per_task_success(by_topology["single"]) if "single" in by_topology else None
    table = {}
    for name, rows in by_topology.items():
        n = len(rows)
        wins = sum(bool(r["correct"]) for r in rows)
        tasks = per_task_success(rows)
        repeated = len(tasks) < n
        if repeated:  # one trial per task: repeats of a task are not independent
            low, high = wilson_interval(sum(tasks.values()), len(tasks))
        else:
            low, high = wilson_interval(wins, n)
        infra = sum(1 for r in rows if r.get("error_type") == "infrastructure")
        costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
        total_cost = sum(costs) if len(costs) == n else None
        walls = [r["wall_s"] for r in rows]
        paired = None
        if baseline is not None and name != "single":
            shared = sorted(set(tasks) & set(baseline))
            diffs = [tasks[t] - baseline[t] for t in shared]
            if diffs:
                paired = {
                    "mean_diff": statistics.fmean(diffs),
                    "better": sum(d > 0 for d in diffs),
                    "worse": sum(d < 0 for d in diffs),
                    "p_value": sign_flip_p(diffs),
                    "shared_tasks": len(shared),
                }
        table[name] = {
            "n": n,
            "tasks": len(tasks),
            "correct": wins,
            "success_rate": wins / n,
            "ci_low": low,
            "ci_high": high,
            "ci_method": "Wilson over tasks" if repeated else "Wilson",
            "success_excl_infra": None if infra == n else wins / (n - infra),
            "errors": sum(1 for r in rows if r.get("error")),
            "infra_errors": infra,
            "refusals": sum(1 for r in rows if r.get("refused")),
            "vs_single": paired,
            "mean_cost_usd": None if total_cost is None else total_cost / n,
            "cost_per_correct_usd": None if total_cost is None or wins == 0 else total_cost / wins,
            "total_cost_usd": total_cost,
            "mean_wall_s": statistics.fmean(walls),
            "median_wall_s": statistics.median(walls),
            "mean_calls": statistics.fmean(r["calls"] for r in rows),
            "mean_tokens": statistics.fmean(r["input_tokens"] + r["output_tokens"] for r in rows),
        }
    return dict(sorted(table.items()))


def _money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _paired(value: dict[str, Any] | None) -> str:
    if value is None:
        return "-"
    return (f"{value['mean_diff'] * 100:+.0f}pp; {value['better']} better, {value['worse']} worse; "
            f"p={value['p_value']:.3g}")


def render(records: list[Record]) -> str:
    if not records:
        return "No records.\n"
    summary = summarise(records)
    setup = records[0]
    lines = [f"# Topology benchmark - {setup.get('model', 'unknown')}, effort {setup.get('effort') or 'n/a'}",
             "", f"{len(records)} runs.", ""]
    lines += [
        "| Topology | Runs | Success | 95% CI | vs single (paired test) | Success excl. infra errors | "
        "Errors (infra) | Refusals | Mean cost | Cost per correct | Mean time | Median time | Calls | Tokens |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        lines.append(
            f"| {name} | {s['n']} | {s['success_rate']:.0%} ({s['correct']}/{s['n']}) | "
            f"{s['ci_low']:.0%}-{s['ci_high']:.0%} | {_paired(s['vs_single'])} | {_pct(s['success_excl_infra'])} | "
            f"{s['errors']} ({s['infra_errors']}) | {s['refusals']} | "
            f"{_money(s['mean_cost_usd'])} | {_money(s['cost_per_correct_usd'])} | "
            f"{s['mean_wall_s']:.2f}s | {s['median_wall_s']:.2f}s | {s['mean_calls']:.1f} | {s['mean_tokens']:.0f} |"
        )
    methods = sorted({s["ci_method"] for s in summary.values()})
    names = list(summary)
    cells = group_by(records, lambda r: (r["family"], r["topology"]))
    lines += ["", "## Success rate by task family", "", "| Family | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
    for family in sorted({r["family"] for r in records}):
        row = []
        for name in names:
            rows = cells.get((family, name), [])
            row.append(f"{sum(bool(r['correct']) for r in rows)}/{len(rows)}" if rows else "-")
        lines.append(f"| {family} | " + " | ".join(row) + " |")
    lines += [
        "",
        f"Intervals: {', '.join(methods)}. To tell whether a topology differs from single, read the "
        "paired 'vs single' column: 'better' and 'worse' count tasks, and a p-value of 0.05 or more "
        "means this run shows no difference. Overlapping intervals alone are not a test.",
        "",
    ]
    return "\n".join(lines)
