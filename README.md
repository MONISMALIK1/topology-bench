# topology-bench

Does wiring several agents together actually beat one agent, once you count the cost?

`topobench` runs the **same tasks** through four multi-agent **topologies**, using the
**same model**. For every run it records whether the answer was right, how many calls
and tokens it used, what it cost, and how long it took. A report puts the topologies
side by side, with 95% confidence intervals, so you can see whether a difference is
real or just noise.

| Topology | Shape | Calls per task |
|---|---|---|
| `single` | One call solves the task. | 1 |
| `pipeline` | Planner, then solver, then checker. | 3 |
| `orchestrator` | A lead splits the task into subtasks, workers solve them in parallel, and the lead combines the results. | 2 + subtasks (at most 3 subtasks by default) |
| `debate` | Two debaters answer independently, revise after reading each other's answers, and a judge decides if they still disagree. Stops early when they agree. | 2 to 7 (with the default 2 rounds) |

## Why

Claims about multi-agent setups ("an orchestrator is more accurate", "this config
prevents drift") are rarely measured against a single agent on the same tasks, and
almost never with cost next to accuracy. A topology that adds 2 percentage points of
accuracy for 6× the tokens may not be worth it, and a gain inside the error bars is
not a gain at all. This tool makes that comparison cheap to run and hard to fudge.

## Install

Requires Python 3.10 or newer. The core has no dependencies.

```bash
git clone https://github.com/MONISMALIK1/topology-bench.git
cd topology-bench
pip install -e ".[anthropic]"     # or: pip install -e .   for the offline fake model only
```

## Quick start (offline, free)

The `fake` model needs no network access or API key. Use it to check the setup; its
numbers say nothing about real models.

```bash
topobench run --model fake --out results/fake.jsonl
topobench report results/fake.jsonl
```

## Running against Claude

Sign in first, using either option:

```bash
ant auth login      # browser sign-in to the Claude Console; or set ANTHROPIC_API_KEY
```

Then run a small batch and look at it before scaling up:

```bash
topobench run --model claude-opus-5-5 --effort medium \
  --per-family 1 --repeats 1 --max-cost 2.00 --out results/opus-small.jsonl
topobench report results/opus-small.jsonl --out results/opus-small.md
```

**This spends real money.** `--max-cost` (default `$1.00`) stops new runs from
starting once the spend reaches the cap. Runs already in flight still finish, so the
total can go over by up to `--concurrency` runs. The first line printed tells you how
many runs are planned.

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--model` | `fake` | `fake`, or a Claude model id (`claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-fable-5-2`) |
| `--effort` | `medium` | `low`, `medium`, `high`, `xhigh` or `max`, sent on every call |
| `--topologies` | all four | comma-separated subset |
| `--repeats` | `1` | runs per task and topology; more repeats give tighter intervals |
| `--per-family` | `2` | tasks per family and difficulty (6 families × 3 difficulties) |
| `--difficulties` | `easy,medium,hard` | subset of the three levels |
| `--families` | all | `arithmetic`, `lists`, `dates`, `word-problem`, `strings`, `bases` |
| `--tasks-file` | none | your own tasks as JSON (see below) |
| `--concurrency` | `4` | runs in parallel |
| `--max-tokens` | `8000` | per call; thinking counts towards it |
| `--debate-rounds` | `2` | revision rounds before the judge |
| `--max-subtasks` | `3` | orchestrator cap |
| `--price-in`, `--price-out` | built-in table | override prices, in USD per million tokens |

## Tasks

The built-in suite is generated from `--seed`. Every expected answer is computed by
code, so the answer key is correct. Each family is multi-step, and the step count
grows with difficulty:

- **arithmetic**: chains of add, subtract and multiply
- **lists**: deduplicate, filter, sort and sum
- **dates**: add or subtract days from a date
- **word-problem**: people giving, eating and doubling apples
- **strings**: chains of word and letter transformations
- **bases**: base conversion, including between two non-decimal bases

List the tasks, or export them to edit:

```bash
topobench tasks --per-family 1
topobench tasks --export my-tasks.json
```

Bring your own tasks as a JSON list:

```json
[
  {"id": "q1", "family": "logic", "difficulty": "hard",
   "prompt": "...", "answer": "42", "kind": "int"}
]
```

`kind` sets how answers are compared:
- `int`: numeric equality, so `1,234` matches `1234`
- `exact`: whitespace-insensitive, case-sensitive
- `text_ci`: whitespace- and case-insensitive

Models must end their reply with `<answer>...</answer>`; every topology asks for this.

**A note on difficulty.** A strong model may solve most built-in tasks with every
topology. That result is still informative: it shows the extra calls buying nothing.
To find where topologies really differ, use `--difficulties hard`, add repeats, or load
harder tasks of your own.

## Reading the report

```
| Topology | Runs | Success | 95% CI | Errors | Refusals | Mean cost | Cost per correct | Mean time | Median time | Calls | Tokens |
```

- **Success**: the share of runs with the correct final answer. Errors and refusals
  count as failures and are also listed in their own columns. No run is ever dropped.
- **95% CI**: the [Wilson score interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval).
  If two topologies' intervals overlap, this run cannot tell them apart.
- **Cost per correct**: total cost divided by correct answers. This is usually the
  number to compare.
- **Median time** is reported because a few rate-limited calls can skew the mean.

A second table breaks success down by task family.

Raw results are JSONL, one record per run, with the tokens, stop reasons, the final
answer and notes such as `decompose_fallback` or `agreed_after_round_1`. Keep the raw
files when you publish numbers, so others can recompute them.

## Method and fairness

- **Same model and effort for every topology.** Each call goes through one tracer that
  counts calls, tokens and stop reasons the same way for all of them.
- **Fair under the cost cap.** Runs are scheduled repeat by repeat, then task by task,
  with the topologies interleaved inside each task. If the cost cap stops a run early,
  every topology has covered the same tasks.
- **No silent model switching.** Server-side refusal fallbacks are not used, because
  they would answer with a different model. A refusal is recorded as a refusal.
- **List prices.** Prices come from a snapshot of Anthropic's list prices (cached
  2026-11-03), in `src/topobench/pricing.py`. Prompt caching and batch discounts are
  not modelled, so costs for multi-call topologies are upper bounds. Raw token counts
  are stored, so cost can be recomputed at any price.
- **Compare within one run.** Wall time depends on the network and rate limits, so
  compare topologies run together, not across days.

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

```
src/topobench/
  models.py      model backends (Claude, fake, scripted) and the call tracer
  tasks.py       seeded task families and JSON import/export
  answers.py     answer extraction and comparison
  topologies.py  single, pipeline, orchestrator, debate
  runner.py      runs the matrix, enforces the cost cap, writes JSONL
  report.py      Wilson intervals and markdown tables
  pricing.py     price table and cost calculation
  cli.py         the topobench command
```

## Not included yet

Mesh and blackboard topologies, tool-using or coding tasks, other model providers,
prompt-caching-aware costs, and a router that picks a topology per task.
