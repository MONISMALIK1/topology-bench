"""Turn JSONL run records into comparison tables.

Intervals: with one run per task, a Wilson interval over runs. With repeats, runs of
the same task are not independent, so the interval comes from a bootstrap over tasks.
The "vs single" column is a paired comparison on the tasks both topologies ran.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

Z_95 = 1.959964
BOOTSTRAP_SAMPLES = 2000
Record = dict[str, Any]


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. (0, 0) when n is 0."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean_interval(values: list[float], samples: int = BOOTSTRAP_SAMPLES, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean of `values` (one value per task)."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choices(values, k=k)) / k for _ in range(samples))
    return (means[int(0.025 * samples)], means[min(samples - 1, int(0.975 * samples))])


def group_by(records: Iterable[Record], key: Callable[[Record], Any]) -> dict[Any, list[Record]]:
    groups: dict[Any, list[Record]] = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    return groups


def per_task_success(rows: list[Record]) -> dict[str, float]:
    return {task: sum(bool(r["correct"]) for r in rs) / len(rs) for task, rs in group_by(rows, lambda r: r["task_id"]).items()}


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


def _check_single_setup(records: list[Record]) -> None:
    setups = {(r.get("model"), r.get("effort")) for r in records}
    if len(setups) > 1:
        raise ValueError(f"results mix several model/effort setups {sorted(map(str, setups))}; report them separately")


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
        low, high = bootstrap_mean_interval(list(tasks.values())) if repeated else wilson_interval(wins, n)
        infra = sum(1 for r in rows if r.get("error_type") == "infrastructure")
        costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
        total_cost = sum(costs) if len(costs) == n else None
        walls = [r["wall_s"] for r in rows]
        paired = None
        if baseline is not None and name != "single":
            shared = sorted(set(tasks) & set(baseline))
            diffs = [tasks[t] - baseline[t] for t in shared]
            if diffs:
                paired = (statistics.fmean(diffs), *bootstrap_mean_interval(diffs), len(shared))
        table[name] = {
            "n": n,
            "tasks": len(tasks),
            "correct": wins,
            "success_rate": wins / n,
            "ci_low": low,
            "ci_high": high,
            "ci_method": "bootstrap over tasks" if repeated else "Wilson",
            "success_excl_infra": None if infra == n else wins / (n - infra),
            "errors": sum(1 for r in rows if r.get("error")),
            "infra_errors": infra,
            "refusals": sum(1 for r in rows if r.get("refused")),
            "vs_single": paired,  # (mean difference, low, high, shared tasks)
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


def _paired(value: tuple[float, float, float, int] | None) -> str:
    if value is None:
        return "-"
    mean, low, high, _ = value
    return f"{mean * 100:+.0f}pp ({low * 100:+.0f} to {high * 100:+.0f})"


def render(records: list[Record]) -> str:
    if not records:
        return "No records.\n"
    summary = summarise(records)
    setup = records[0]
    lines = [f"# Topology benchmark - {setup.get('model', 'unknown')}, effort {setup.get('effort') or 'n/a'}",
             "", f"{len(records)} runs.", ""]
    lines += [
        "| Topology | Runs | Success | 95% CI | vs single (paired, 95% CI) | Success excl. infra errors | "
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
        f"Intervals: {', '.join(methods)}. To tell whether a topology beats single, read the paired "
        "'vs single' column: if its interval includes 0, this run shows no difference.",
        "",
    ]
    return "\n".join(lines)
