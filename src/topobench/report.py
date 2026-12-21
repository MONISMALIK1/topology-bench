"""Turn JSONL run records into comparison tables."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

Z_95 = 1.959964


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. (0, 0) when n is 0."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_records(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: not valid JSON ({exc.msg})") from exc
    return records


def summarise(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[r["topology"]].append(r)
    table = {}
    for name, rows in groups.items():
        n = len(rows)
        wins = sum(bool(r["correct"]) for r in rows)
        costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
        total_cost = sum(costs) if len(costs) == n else None
        walls = [r["wall_s"] for r in rows]
        low, high = wilson_interval(wins, n)
        table[name] = {
            "n": n,
            "correct": wins,
            "success_rate": wins / n,
            "ci_low": low,
            "ci_high": high,
            "errors": sum(1 for r in rows if r.get("error")),
            "refusals": sum(1 for r in rows if r.get("refused")),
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


def render(records: list[dict[str, Any]]) -> str:
    if not records:
        return "No records.\n"
    models = sorted({str(r.get("model", "unknown")) for r in records})
    lines = [f"# Topology benchmark - {', '.join(models)}", "", f"{len(records)} runs.", ""]
    lines += [
        "| Topology | Runs | Success | 95% CI | Errors | Refusals | Mean cost | Cost per correct | "
        "Mean time | Median time | Calls | Tokens |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summarise(records).items():
        lines.append(
            f"| {name} | {s['n']} | {s['success_rate']:.0%} ({s['correct']}/{s['n']}) | "
            f"{s['ci_low']:.0%}-{s['ci_high']:.0%} | {s['errors']} | {s['refusals']} | "
            f"{_money(s['mean_cost_usd'])} | {_money(s['cost_per_correct_usd'])} | "
            f"{s['mean_wall_s']:.2f}s | {s['median_wall_s']:.2f}s | {s['mean_calls']:.1f} | {s['mean_tokens']:.0f} |"
        )
    families = sorted({r["family"] for r in records})
    names = sorted({r["topology"] for r in records})
    lines += ["", "## Success rate by task family", "", "| Family | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
    for family in families:
        cells = []
        for name in names:
            rows = [r for r in records if r["family"] == family and r["topology"] == name]
            wins = sum(bool(r["correct"]) for r in rows)
            cells.append(f"{wins}/{len(rows)}" if rows else "-")
        lines.append(f"| {family} | " + " | ".join(cells) + " |")
    lines += ["", "Intervals overlap? Then this run cannot tell those topologies apart; add tasks or repeats.", ""]
    return "\n".join(lines)
