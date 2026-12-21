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

        class Refuser:
            name = "refuser"

            def complete(self, system, prompt, max_tokens):
                return Completion("", 10, 0, "refusal")

        record = runner.run_benchmark(Refuser(), self.suite[:1], ["single"], self.out, prices=(0, 0)).records[0]
        self.assertTrue(record["refused"])
        self.assertFalse(record["correct"])

    def test_cost_cap_stops_new_runs(self):
        model = ScriptedModel(lambda s, p: "<answer>1</answer>")
        # each single run costs roughly a few hundred tokens at $1M/MTok -> well over $0.0001
        summary = runner.run_benchmark(model, self.suite, ["single"], self.out, concurrency=1,
                                       max_cost=0.0001, prices=(1_000_000.0, 1_000_000.0))
        self.assertEqual(len(summary.records), 1)
        self.assertEqual(summary.skipped, len(self.suite) - 1)

    def test_cost_cap_needs_prices(self):
        with self.assertRaises(ValueError):
            runner.run_benchmark(FakeModel({}), self.suite, ["single"], self.out, max_cost=1.0, prices=None)

    def test_job_order_interleaves_topologies(self):
        jobs = runner.plan_jobs(self.suite[:2], ["single", "debate"], 1)
        self.assertEqual([j[2] for j in jobs], ["single", "debate", "single", "debate"])


class ReportTest(unittest.TestCase):
    def test_wilson(self):
        low, high = report.wilson_interval(8, 10)
        self.assertAlmostEqual(low, 0.4902, places=3)
        self.assertAlmostEqual(high, 0.9433, places=3)
        self.assertEqual(report.wilson_interval(0, 0), (0.0, 0.0))
        self.assertAlmostEqual(report.wilson_interval(10, 10)[1], 1.0)

    def test_summary_numbers(self):
        rows = [
            {"topology": "single", "family": "f", "correct": True, "cost_usd": 0.02, "wall_s": 1.0,
             "calls": 1, "input_tokens": 10, "output_tokens": 5, "error": None, "refused": False},
            {"topology": "single", "family": "f", "correct": False, "cost_usd": 0.04, "wall_s": 3.0,
             "calls": 1, "input_tokens": 10, "output_tokens": 5, "error": "Boom", "refused": False},
        ]
        s = report.summarise(rows)["single"]
        self.assertEqual((s["n"], s["correct"], s["errors"]), (2, 1, 1))
        self.assertAlmostEqual(s["mean_cost_usd"], 0.03)
        self.assertAlmostEqual(s["cost_per_correct_usd"], 0.06)
        self.assertEqual(s["median_wall_s"], 2.0)
        self.assertIn("| single | 2 | 50% (1/2)", report.render(rows))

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

    def test_unknown_topology_and_price(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["run", "--topologies", "mesh"]), 2)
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
