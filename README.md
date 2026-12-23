# topology-bench

[![tests](https://github.com/MONISMALIK1/topology-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/MONISMALIK1/topology-bench/actions/workflows/tests.yml)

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
numbers say nothing about real models. It always gives the same reply to the same
prompt, so `--repeats` with it only duplicates rows.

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
topobench run --model claude-opus-5-6 --effort medium \
  --per-family 1 --repeats 1 --max-cost 2.00 --out results/opus-small.jsonl
topobench report results/opus-small.jsonl --out results/opus-small.md
```

**This spends real money.** `--max-cost` (default `$1.00`) stops new tasks from
starting once the spend reaches the cap. Tasks already running finish on every
topology, so the total can go over the cap by up to `--concurrency` tasks. Each task
runs on all four topologies, up to 16 calls in total. At the default cap of 8,000
output tokens per call, one task can cost up to about $2.60 on Opus 5.6, so with
`--concurrency 4` the overshoot can reach about $10 in the worst case. Most tasks cost
far less. Start small. The first line printed tells you
how many runs are planned.

An existing results file is never overwritten unless you pass `--force`. If no
credentials are found, or the API rejects your credentials, permissions, model name or a setting (a 400 such as an
invalid `--max-tokens`), the run stops at the first such error instead of filling the
file with failures. Every record is written as soon as its run finishes, so stopping
a run loses nothing already paid for.

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--model` | `fake` | `fake`, or a Claude model id (`claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5`, `claude-fable-5-2`, or the earlier `claude-opus-5-5` and `claude-sonnet-5-5`) |
| `--effort` | `medium` | `low`, `medium`, `high`, `xhigh` or `max`, sent on every call |
| `--topologies` | all four | comma-separated subset |
| `--repeats` | `1` | runs per task and topology; repeats measure run-to-run variation, more tasks narrow the intervals more |
| `--per-family` | `2` | tasks per family and difficulty (6 families × 3 difficulties) |
| `--difficulties` | `easy,medium,hard` | subset of the three levels |
| `--families` | all | `arithmetic`, `lists`, `dates`, `word-problem`, `strings`, `bases` |
| `--tasks-file` | none | your own tasks as JSON (see below) |
| `--concurrency` | `4` | tasks in parallel; each task runs its topologies one after another |
| `--max-tokens` | `8000` | per call; thinking counts towards it |
| `--debate-rounds` | `2` | revision rounds before the judge |
| `--max-subtasks` | `3` | orchestrator cap |
| `--price-in`, `--price-out` | built-in table | override prices, in USD per million tokens |
| `--force` | off | overwrite `--out` if it exists |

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
- `int`: the single integer in the answer must equal the expected one. `1,234`, `1 234`,
  `77.`, `**77**`, `$77` and `77 apples` all match the number they contain;
  `from 3 to 77` matches nothing, because it holds two numbers.
- `exact`: case-sensitive. Whitespace differences and any mix of code ticks, quotes,
  bold and a final period around the answer are forgiven.
- `text_ci`: like `exact`, but case-insensitive.

Models must end their reply with `<answer>...</answer>`; every topology asks for this.
Matching forgives formatting so that the success rate measures reasoning, not how an
answer was written. The raw answer is stored with every run, so results can be re-scored.

**A note on difficulty.** A strong model may solve most built-in tasks with every
topology. That result is still informative: it shows the extra calls buying nothing.
To find where topologies really differ, use `--difficulties hard`, add repeats, or load
harder tasks of your own.

## Reading the report

```
| Topology | Runs | Success | 95% CI | vs single (paired test) | Success excl. infra errors | Errors (infra) | Refusals | Truncated | Mean cost | Cost per correct | Mean time | Median time | Calls | Tokens |
```

- **Success**: the share of runs with the correct final answer. Errors and refusals
  count as failures and are also listed in their own columns. No run is ever dropped.
- **95% CI**: the [Wilson score interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval)
  for the success rate. With repeats, each task counts as one trial, scored by its
  share of correct repeats. Repeats of a task are not independent, and counting each
  one would make the interval look narrower than it is.
- **vs single**: a paired comparison with `single` on the tasks both ran. It shows the
  difference in success rate in percentage points, how many tasks this topology did
  better and worse on, a p-value, and the same p-value after Holm correction. With one run per task the p-value comes from an
  exact sign test (McNemar's exact test). With repeats it comes from a sign-flip
  permutation test on the per-task differences, which is exact up to 16 differing tasks
  and seeded Monte Carlo beyond that.
  **This is the column to use when asking "is this topology better?"** Three topologies
  tested against one baseline have three chances of a false positive, so judge by the
  Holm p-value, which corrects for that. A value of 0.05 or more means this run shows no difference. For example, winning 5 tasks and
  losing none gives p = 0.0625 before correction: not enough evidence yet. Overlapping success intervals
  alone are not a test.
- **Success excl. infra errors**: the success rate leaving out runs that failed because
  of the API or the network (rate limits, server errors and overload, timeouts) rather
  than the topology. Multi-call topologies hit these more often, so compare both
  numbers. Each topology drops its own failed runs here. The paired column does not
  drop them, so it compares every shared task.
- **Truncated**: runs where at least one call hit `--max-tokens`. Its answer may be cut
  off, so if this is not 0, raise the limit before drawing conclusions.
- **Cost per correct**: total cost divided by correct answers. This is usually the
  cost number to compare.
- **Median time** is reported because a few rate-limited calls can skew the mean.

Further tables break success down by task family and by difficulty.

Raw results are JSONL, one record per run. Each record holds:
- the tokens, stop reasons and calls (including calls that failed)
- the raw final answer, the error and its type (`infrastructure` or `internal`)
- notes such as `decompose_fallback` or `agreed_after_round_1`
- the SHA-256 of the task prompt; the report groups tasks by it, so the same id with a
  different prompt never pools
- every setting needed to reproduce the run: model, effort, seed, suite options,
  token and topology limits, and the package version

Keep the raw files when you publish numbers, so others can recompute them. A report
refuses to merge results that differ in model, effort, seed, suite options, task file
or limits.

## Method and fairness

- **Same model and effort for every topology.** Each call goes through one tracer that
  counts calls, tokens and stop reasons the same way for all of them.
- **Fair under the cost cap.** Work is scheduled in groups of one task on every
  topology, and the cap is checked before each group starts. If the cap stops a run
  early, every topology has covered the same tasks. Inside a group the topologies run
  in a seeded random order, so none always goes first or last.
- **Debate agreement is judged like scoring.** Debaters who give equivalent answers
  (`FF` and `ff` for a case-insensitive task, `1,234` and `1234`) count as agreeing,
  so debate is not pushed into extra rounds by formatting.
- **Stable task ids.** Each task has its own random stream, so `lists-easy-0` names the
  same task whatever `--per-family` or `--families` you choose.
- **No silent model switching.** Server-side refusal fallbacks are not used, because
  they would answer with a different model. A refusal is recorded as a refusal.
- **List prices.** Prices come from a snapshot of Anthropic's list prices (checked
  2026-12-23), in `src/topobench/pricing.py`. Prompt caching and batch discounts are
  not modelled, so costs for multi-call topologies are upper bounds. Raw token counts
  are stored, so cost can be recomputed at any price.
- **Retries before failure.** The Claude client retries transient API errors up to 6
  times before a call counts as failed.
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

## License

MIT. See [LICENSE](LICENSE).
