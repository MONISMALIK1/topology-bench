"""Command line: `topobench tasks`, `topobench run`, `topobench report`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from topobench import __version__, report, runner, tasks, topologies
from topobench.models import AnthropicModel, FakeModel
from topobench.pricing import price_for


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _load_suite(args: argparse.Namespace) -> list[tasks.Task]:
    if args.tasks_file:
        return tasks.load_tasks(Path(args.tasks_file))
    return tasks.build_suite(
        seed=args.seed, per_family=args.per_family,
        difficulties=tuple(_csv(args.difficulties)),
        families=tuple(_csv(args.families)) if args.families else None,
    )


def _add_suite_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tasks-file", help="JSON task file to use instead of the built-in suite")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per-family", type=int, default=2, help="tasks per family and difficulty")
    p.add_argument("--difficulties", default="easy,medium,hard")
    p.add_argument("--families", help=f"comma-separated subset of: {', '.join(tasks.FAMILIES)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="topobench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_tasks = sub.add_parser("tasks", help="list the task suite, or export it to JSON")
    _add_suite_args(p_tasks)
    p_tasks.add_argument("--export", help="write the suite to this JSON file")

    p_run = sub.add_parser("run", help="run topologies on the suite and write JSONL results")
    _add_suite_args(p_run)
    p_run.add_argument("--model", default="fake", help="'fake' (offline) or a Claude model id, e.g. claude-opus-5-5")
    p_run.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p_run.add_argument("--topologies", default=",".join(topologies.TOPOLOGIES))
    p_run.add_argument("--repeats", type=int, default=1)
    p_run.add_argument("--concurrency", type=int, default=4)
    p_run.add_argument("--max-tokens", type=int, default=8000, help="per model call")
    p_run.add_argument("--max-cost", type=float, default=1.0,
                       help="stop starting new tasks once this many USD are spent (default 1.0). Tasks already "
                            "running finish, so the total can exceed the cap by up to --concurrency tasks, "
                            "each run on every topology")
    p_run.add_argument("--price-in", type=float, help="override input price, USD per million tokens")
    p_run.add_argument("--price-out", type=float, help="override output price, USD per million tokens")
    p_run.add_argument("--fake-accuracy", type=float, default=0.8, help="fake model only")
    p_run.add_argument("--debate-rounds", type=int, default=2)
    p_run.add_argument("--max-subtasks", type=int, default=3)
    p_run.add_argument("--out", default="results/results.jsonl")
    p_run.add_argument("--force", action="store_true", help="overwrite --out if it already exists")

    p_report = sub.add_parser("report", help="summarise a JSONL results file")
    p_report.add_argument("results")
    p_report.add_argument("--out", help="also write the markdown report to this file")
    return parser


def cmd_tasks(args: argparse.Namespace) -> int:
    suite = _load_suite(args)
    if args.export:
        tasks.save_tasks(suite, Path(args.export))
        print(f"Wrote {len(suite)} tasks to {args.export}")
        return 0
    for t in suite:
        print(f"{t.id}\t{t.kind}\t{t.answer}\t{t.prompt[:90]}")
    return 0


def _validate_run_args(args: argparse.Namespace, names: list[str]) -> str | None:
    unknown = [n for n in names if n not in topologies.TOPOLOGIES]
    if unknown or not names:
        return f"unknown or missing topology: {unknown or names}"
    for flag in ("repeats", "concurrency", "max_tokens", "per_family", "max_subtasks"):
        if getattr(args, flag) < 1:
            return f"--{flag.replace('_', '-')} must be at least 1"
    if args.max_cost < 0 or args.debate_rounds < 0:
        return "--max-cost and --debate-rounds must not be negative"
    return None


def cmd_run(args: argparse.Namespace) -> int:
    names = _csv(args.topologies)
    problem = _validate_run_args(args, names)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    prices = price_for(args.model, args.price_in, args.price_out)
    if prices is None:
        print(f"error: no price known for {args.model}; pass --price-in and --price-out", file=sys.stderr)
        return 2
    suite = _load_suite(args)
    if args.model == "fake":
        model = FakeModel({t.prompt: t.answer for t in suite}, accuracy=args.fake_accuracy, seed=args.seed)
    else:
        model = AnthropicModel(args.model, effort=args.effort)
    jobs = len(suite) * len(names) * args.repeats
    print(f"Running {jobs} runs ({len(suite)} tasks x {len(names)} topologies x {args.repeats} repeats) "
          f"on {args.model}, cost cap ${args.max_cost:.2f}", file=sys.stderr)
    summary = runner.run_benchmark(
        model, suite, names, Path(args.out),
        repeats=args.repeats, concurrency=args.concurrency, max_cost=args.max_cost, prices=prices,
        max_tokens=args.max_tokens, seed=args.seed, overwrite=args.force,
        topology_options={"rounds": args.debate_rounds, "max_subtasks": args.max_subtasks},
        meta={
            # Everything needed to reproduce the run travels with every record.
            "model": args.model, "effort": args.effort if args.model != "fake" else None,
            "seed": args.seed, "per_family": args.per_family, "difficulties": args.difficulties,
            "families": args.families, "tasks_file": args.tasks_file, "max_tokens": args.max_tokens,
            "debate_rounds": args.debate_rounds, "max_subtasks": args.max_subtasks,
            "fake_accuracy": args.fake_accuracy if args.model == "fake" else None,
            "topobench_version": __version__,
        },
    )
    print(f"Wrote {len(summary.records)} records to {args.out}; spent ${summary.spent_usd:.4f}", file=sys.stderr)
    if summary.fatal_error:
        print(f"Stopped early after a fatal error, {summary.skipped} runs not started: {summary.fatal_error}",
              file=sys.stderr)
        return 1
    if summary.skipped:
        print(f"Skipped {summary.skipped} runs: cost cap reached", file=sys.stderr)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    text = report.render(report.load_records(Path(args.results)))
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return {"tasks": cmd_tasks, "run": cmd_run, "report": cmd_report}[args.command](args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
