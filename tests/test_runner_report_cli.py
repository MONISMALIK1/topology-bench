import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from topobench import cli, report, runner, tasks
from topobench.models import Completion, FakeModel, ScriptedModel
from topobench.pricing import cost_usd, price_for

FIELDS = {"topology", "task_id", "repeat", "correct", "answer", "expected", "calls", "input_tokens",
          "output_tokens", "cost_usd", "wall_s", "stop_reasons", "error"}


class PricingTest(unittest.TestCase):
    def test_price_lookup_and_override(self):
        self.assertEqual(price_for("claude-opus-5-5"), (4.0, 20.0))
        self.assertIsNone(price_for("some-unknown-model"))
        self.assertEqual(price_for("some-unknown-model", 1.0, 2.0), (1.0, 2.0))
        self.assertEqual(price_for("claude-opus-5-5", price_in=3.0), (3.0, 20.0))

    def test_cost(self):
        self.assertAlmostEqual(cost_usd(1_000_000, 500_000, (4.0, 20.0)), 14.0)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.out = Path(self.dir.name) / "r.jsonl"
        self.suite = tasks.build_suite(per_family=1, difficulties=("easy",))

    def tearDown(self):
        self.dir.cleanup()

    def test_one_record_per_run_with_all_fields(self):
        model = FakeModel({t.prompt: t.answer for t in self.suite}, accuracy=1.0)
        summary = runner.run_benchmark(model, self.suite, ["single", "debate"], self.out, repeats=2, prices=(0, 0))
        lines = [json.loads(x) for x in self.out.read_text().splitlines()]
        self.assertEqual(len(lines), len(self.suite) * 2 * 2)
        self.assertEqual(len(summary.records), len(lines))
        for record in lines:
            self.assertTrue(FIELDS <= record.keys())
            self.assertTrue(record["correct"])

    def test_errors_and_refusals_are_recorded_failures(self):
        class Broken:
            name = "broken"

            def complete(self, system, prompt, max_tokens):
                raise ConnectionError("network down")

        summary = runner.run_benchmark(Broken(), self.suite[:1], ["single"], self.out, prices=(0, 0))
        record = summary.records[0]
        self.assertFalse(record["correct"])
        self.assertIn("ConnectionError", record["error"])
        self.assertEqual(record["error_type"], "infrastructure")
        self.assertEqual((record["calls"], record["failed_calls"]), (0, 1))

        class Refuser:
            name = "refuser"

            def complete(self, system, prompt, max_tokens):
                return Completion("", 10, 0, "refusal")

        record = runner.run_benchmark(Refuser(), self.suite[:1], ["single"], self.out, prices=(0, 0),
                                      overwrite=True).records[0]
        self.assertTrue(record["refused"])
        self.assertFalse(record["correct"])

    def test_refuses_to_overwrite_results(self):
        self.out.write_text("precious\n")
        model = FakeModel({})
        with self.assertRaisesRegex(ValueError, "already exists"):
            runner.run_benchmark(model, self.suite, ["single"], self.out, prices=(0, 0))
        self.assertEqual(self.out.read_text(), "precious\n")
        runner.run_benchmark(model, self.suite, ["single"], self.out, prices=(0, 0), overwrite=True)
        self.assertNotIn("precious", self.out.read_text())

    def test_fatal_error_stops_the_run(self):
        class AuthenticationError(Exception):
            pass

        class BadKey:
            name = "bad-key"

            def complete(self, system, prompt, max_tokens):
                raise AuthenticationError("invalid x-api-key")

        summary = runner.run_benchmark(BadKey(), self.suite, ["single"], self.out, concurrency=1, prices=(0, 0))
        self.assertEqual(len(summary.records), 1)
        self.assertEqual(summary.skipped, len(self.suite) - 1)
        self.assertIn("AuthenticationError", summary.fatal_error)

    def test_cost_cap_covers_every_topology_for_the_same_tasks(self):
        model = ScriptedModel(lambda s, p: "<answer>1</answer>")
        names = ["single", "pipeline", "orchestrator", "debate"]
        for concurrency in (1, 3):
            with self.subTest(concurrency=concurrency):
                summary = runner.run_benchmark(model, self.suite, names, self.out, concurrency=concurrency,
                                               max_cost=0.0001, prices=(1_000_000.0, 1_000_000.0), overwrite=True)
                tasks_by_topology = {n: {r["task_id"] for r in summary.records if r["topology"] == n} for n in names}
                self.assertEqual(len({frozenset(v) for v in tasks_by_topology.values()}), 1)
                self.assertGreaterEqual(len(tasks_by_topology["single"]), 1)
                self.assertLessEqual(len(tasks_by_topology["single"]), concurrency)
                self.assertEqual(summary.skipped + len(summary.records), len(self.suite) * len(names))

    def test_cost_cap_needs_prices(self):
        with self.assertRaises(ValueError):
            runner.run_benchmark(FakeModel({}), self.suite, ["single"], self.out, max_cost=1.0, prices=None)

    def test_topology_order_is_shuffled_per_task_with_a_seed(self):
        names = ["single", "pipeline", "orchestrator", "debate"]
        suite = tasks.build_suite(per_family=3)
        groups = runner.plan_groups(suite, names, 1, seed=0)
        self.assertEqual(groups, runner.plan_groups(suite, names, 1, seed=0))
        self.assertTrue(all(sorted(order) == sorted(names) for _, _, order in groups))
        self.assertGreater(len({order[0] for _, _, order in groups}), 1)  # no topology is always first

    def test_records_carry_prompt_hash(self):
        model = FakeModel({t.prompt: t.answer for t in self.suite}, accuracy=1.0)
        record = runner.run_benchmark(model, self.suite[:1], ["single"], self.out, prices=(0, 0)).records[0]
        self.assertEqual(record["prompt_sha256"], runner.prompt_hash(self.suite[0].prompt))


def row(topology, task, correct, **extra):
    base = {"topology": topology, "task_id": task, "family": "f", "correct": correct, "cost_usd": 0.01,
            "wall_s": 1.0, "calls": 1, "input_tokens": 10, "output_tokens": 5, "error": None, "refused": False}
    return {**base, **extra}


class ReportTest(unittest.TestCase):
    def test_wilson(self):
        low, high = report.wilson_interval(8, 10)
        self.assertAlmostEqual(low, 0.4902, places=3)
        self.assertAlmostEqual(high, 0.9433, places=3)
        self.assertEqual(report.wilson_interval(0, 0), (0.0, 0.0))
        self.assertAlmostEqual(report.wilson_interval(10, 10)[1], 1.0)

    def test_summary_numbers(self):
        rows = [
            row("single", "a", True, cost_usd=0.02, wall_s=1.0),
            row("single", "b", False, cost_usd=0.04, wall_s=3.0, error="Boom", error_type="internal"),
        ]
        s = report.summarise(rows)["single"]
        self.assertEqual((s["n"], s["correct"], s["errors"], s["ci_method"]), (2, 1, 1, "Wilson"))
        self.assertAlmostEqual(s["mean_cost_usd"], 0.03)
        self.assertAlmostEqual(s["cost_per_correct_usd"], 0.06)
        self.assertEqual(s["median_wall_s"], 2.0)
        self.assertIn("| single | 2 | 50% (1/2)", report.render(rows))

    def test_infrastructure_errors_reported_separately(self):
        rows = [row("single", "a", True), row("single", "b", False, error="RateLimitError: 429",
                                                     error_type="infrastructure")]
        s = report.summarise(rows)["single"]
        self.assertEqual((s["success_rate"], s["success_excl_infra"], s["infra_errors"]), (0.5, 1.0, 1))

    def test_repeats_use_task_bootstrap_not_wilson(self):
        # 10 tasks, each run 5 times with identical results: really 10 trials, not 50.
        rows = [row("single", f"t{i}", i < 8, repeat=r) for i in range(10) for r in range(5)]
        s = report.summarise(rows)["single"]
        self.assertEqual(s["ci_method"], "bootstrap over tasks")
        naive_low, naive_high = report.wilson_interval(40, 50)
        self.assertGreater(s["ci_high"] - s["ci_low"], naive_high - naive_low)

    def test_paired_comparison_against_single(self):
        rows = []
        for i in range(20):
            rows.append(row("single", f"t{i}", i < 10))
            rows.append(row("debate", f"t{i}", i < 15))
        mean, low, high, shared = report.summarise(rows)["debate"]["vs_single"]
        self.assertAlmostEqual(mean, 0.25)
        self.assertEqual(shared, 20)
        self.assertGreater(low, 0)  # debate wins 5 tasks and loses none: a clear paired gain
        self.assertIn("+25pp", report.render(rows))
        self.assertIsNone(report.summarise(rows)["single"]["vs_single"])

    def test_mixed_setups_rejected(self):
        rows = [row("single", "a", True, model="m1"), row("single", "a", True, model="m2")]
        with self.assertRaisesRegex(ValueError, "mix"):
            report.summarise(rows)

    def test_bad_jsonl_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.jsonl"
            path.write_text('{"a": 1}\nnot json\n')
            with self.assertRaisesRegex(ValueError, ":2:"):
                report.load_records(path)


class CliTest(unittest.TestCase):
    def test_fake_run_then_report(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r.jsonl"
            err = io.StringIO()
            with redirect_stderr(err):
                code = cli.main(["run", "--model", "fake", "--per-family", "1", "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertEqual(len(out.read_text().splitlines()), len(tasks.FAMILIES) * 3 * 4)
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["report", str(out), "--out", str(Path(d) / "r.md")]), 0)
            for name in ("single", "pipeline", "orchestrator", "debate"):
                self.assertIn(f"| {name} |", buf.getvalue())
            self.assertIn("Success rate by task family", (Path(d) / "r.md").read_text())
            with redirect_stderr(io.StringIO()):  # a second run must not overwrite without --force
                self.assertEqual(cli.main(["run", "--per-family", "1", "--out", str(out)]), 2)
                self.assertEqual(cli.main(["run", "--per-family", "1", "--out", str(out), "--force"]), 0)
            record = json.loads(out.read_text().splitlines()[0])
            self.assertEqual((record["per_family"], record["topobench_version"]), (1, "0.1.0"))

    def test_unknown_topology_bad_values_and_price(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["run", "--topologies", "mesh"]), 2)
            self.assertEqual(cli.main(["run", "--per-family", "0"]), 2)
            self.assertEqual(cli.main(["run", "--max-cost", "-1"]), 2)
            with mock.patch.object(cli, "AnthropicModel"):
                self.assertEqual(cli.main(["run", "--model", "claude-unknown-1"]), 2)

    def test_export_tasks(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["tasks", "--per-family", "1", "--export", str(path)]), 0)
            self.assertEqual(len(tasks.load_tasks(path)), len(tasks.FAMILIES) * 3)


class AnthropicModelTest(unittest.TestCase):
    def test_request_shape_and_parsing(self):
        fake_sdk = mock.MagicMock()
        response = mock.MagicMock()
        response.content = [mock.MagicMock(type="thinking"), mock.MagicMock(type="text", text="<answer>3</answer>")]
        response.usage.input_tokens, response.usage.output_tokens = 12, 34
        response.stop_reason = "end_turn"
        fake_sdk.Anthropic.return_value.messages.create.return_value = response
        with mock.patch.dict("sys.modules", {"anthropic": fake_sdk}):
            from topobench.models import AnthropicModel
            model = AnthropicModel("claude-opus-5-5", effort="low")
            completion = model.complete("sys", "hi", 100)
        kwargs = fake_sdk.Anthropic.return_value.messages.create.call_args.kwargs
        self.assertEqual(kwargs["output_config"], {"effort": "low"})
        self.assertEqual(kwargs["model"], "claude-opus-5-5")
        self.assertEqual(kwargs["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(completion, Completion("<answer>3</answer>", 12, 34, "end_turn"))


if __name__ == "__main__":
    unittest.main()
