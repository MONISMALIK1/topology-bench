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
        self.assertEqual(price_for("claude-opus-5-6"), (4.0, 20.0))
        self.assertEqual(price_for("claude-sonnet-5-6"), (2.0, 10.0))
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

    def test_fatal_error_stops_the_other_topologies_of_the_same_task(self):
        class NotFoundError(Exception):
            pass

        def fail(system, prompt):
            raise NotFoundError("no such model")

        names = ["single", "pipeline", "debate"]
        summary = runner.run_benchmark(ScriptedModel(fail), self.suite, names, self.out, concurrency=1, prices=(0, 0))
        self.assertEqual(len(summary.records), 1)
        self.assertEqual(summary.skipped, len(self.suite) * len(names) - 1)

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

    def test_repeats_count_tasks_not_runs(self):
        # 10 tasks, each run 5 times with identical results: really 10 trials, not 50.
        rows = [row("single", f"t{i}", i < 8, repeat=r) for i in range(10) for r in range(5)]
        s = report.summarise(rows)["single"]
        self.assertEqual(s["ci_method"], "Wilson over tasks")
        self.assertAlmostEqual(s["ci_low"], report.wilson_interval(8, 10)[0])
        naive_low, naive_high = report.wilson_interval(40, 50)
        self.assertGreater(s["ci_high"] - s["ci_low"], naive_high - naive_low)

    def test_repeats_all_correct_interval_is_not_degenerate(self):
        rows = [row("single", f"t{i}", True, repeat=r) for i in range(36) for r in range(3)]
        s = report.summarise(rows)["single"]
        self.assertLess(s["ci_low"], 0.95)  # 36 tasks cannot prove 100%
        self.assertAlmostEqual(s["ci_low"], report.wilson_interval(36, 36)[0])

    def test_paired_five_wins_is_not_significant(self):
        rows = []
        for i in range(20):
            rows.append(row("single", f"t{i}", i < 10))
            rows.append(row("debate", f"t{i}", i < 15))
        paired = report.summarise(rows)["debate"]["vs_single"]
        self.assertAlmostEqual(paired["mean_diff"], 0.25)
        self.assertEqual((paired["better"], paired["worse"], paired["shared_tasks"]), (5, 0, 20))
        self.assertAlmostEqual(paired["p_value"], 0.0625)  # exact McNemar: 2 / 2**5
        self.assertIn("+25pp; 5 better, 0 worse; p=0.0625", report.render(rows))
        self.assertIsNone(report.summarise(rows)["single"]["vs_single"])

    def test_holm_adjustment(self):
        for got, want in zip(report.holm_adjust([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(report.holm_adjust([0.9, 0.6]), [1.0, 1.0])
        self.assertEqual(report.holm_adjust([]), [])

    def test_correction_can_remove_significance(self):
        # Six wins, no losses: p = 0.03125 alone, but not after testing three topologies.
        rows = []
        for i in range(12):
            rows.append(row("single", f"t{i}", i < 6))
            rows.append(row("debate", f"t{i}", True))
            rows.append(row("pipeline", f"t{i}", i < 6))
            rows.append(row("orchestrator", f"t{i}", i < 6))
        paired = report.summarise(rows)["debate"]["vs_single"]
        self.assertAlmostEqual(paired["p_value"], 0.03125)
        self.assertAlmostEqual(paired["p_holm"], 0.09375)
        self.assertIn("p=0.0312, Holm p=0.0938", report.render(rows))

    def test_truncated_runs_are_counted_once_each(self):
        rows = [row("single", "a", False, stop_reasons=["max_tokens", "max_tokens"]),
                row("single", "b", True, stop_reasons=["end_turn"])]
        self.assertEqual(report.summarise(rows)["single"]["truncated"], 1)

    def test_difficulty_table_is_ordered_and_only_shown_when_useful(self):
        rows = [row("single", d, d != "hard", difficulty=d) for d in ("hard", "easy", "medium")]
        text = report.render(rows)
        self.assertLess(text.index("| easy | 1/1 |"), text.index("| medium | 1/1 |"))
        self.assertLess(text.index("| medium | 1/1 |"), text.index("| hard | 0/1 |"))
        self.assertNotIn("by difficulty", report.render(rows[:1]))

    def test_main_table_columns_line_up(self):
        lines = report.render([row("single", "a", True), row("debate", "a", True)]).splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("| Topology"))
        self.assertEqual({line.count("|") for line in lines[start:start + 4]}, {16})

    def test_sign_test_values(self):
        self.assertAlmostEqual(report.sign_test_p(4, 0), 0.125)
        self.assertAlmostEqual(report.sign_test_p(6, 1), 0.125)
        self.assertAlmostEqual(report.sign_test_p(10, 0), 2 / 1024)
        self.assertEqual(report.sign_test_p(0, 0), 1.0)
        self.assertEqual(report.sign_test_p(3, 3), 1.0)

    def test_sign_flip_with_repeats(self):
        self.assertAlmostEqual(report.sign_flip_p([0.5, 0.5, 0.5, 0.0]), 0.25)  # 2 of 8 sign patterns as extreme
        self.assertEqual(report.sign_flip_p([0.0, 0.0]), 1.0)
        big = [1 / 3] * 30  # more than the exact limit: Monte Carlo, still clearly significant
        self.assertLess(report.sign_flip_p(big), 0.001)
        self.assertEqual(report.sign_flip_p(big), report.sign_flip_p(big))  # seeded

    def test_same_task_id_different_prompts_do_not_pool(self):
        rows = [row("single", "t0", True, prompt_sha256="aaa"), row("single", "t0", False, prompt_sha256="bbb")]
        self.assertEqual(report.summarise(rows)["single"]["tasks"], 2)

    def test_mixed_setups_rejected(self):
        rows = [row("single", "a", True, model="m1"), row("single", "a", True, model="m2")]
        with self.assertRaisesRegex(ValueError, "mix"):
            report.summarise(rows)
        rows = [row("single", "a", True, seed=0), row("single", "a", True, seed=1)]
        with self.assertRaisesRegex(ValueError, "'seed'"):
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


class ErrorKindTest(unittest.TestCase):
    def test_classification(self):
        from topobench.models import FATAL_ERRORS, error_kind

        def named(name, status=None):
            exc = type(name, (Exception,), {})("x")
            if status is not None:
                exc.status_code = status
            return exc

        for transient in ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"):
            self.assertEqual(error_kind(named(transient)), "infrastructure", transient)
        self.assertEqual(error_kind(named("APIStatusError", 529)), "infrastructure")
        self.assertEqual(error_kind(ConnectionError()), "infrastructure")
        self.assertEqual(error_kind(named("BadRequestError", 400)), "internal")
        self.assertEqual(error_kind(ValueError()), "internal")
        self.assertIn("BadRequestError", FATAL_ERRORS)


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

    def test_missing_credentials_are_fatal_but_other_type_errors_pass_through(self):
        from topobench.models import FATAL_ERRORS, AnthropicModel, MissingCredentialsError
        fake_sdk = mock.MagicMock()
        create = fake_sdk.Anthropic.return_value.messages.create
        with mock.patch.dict("sys.modules", {"anthropic": fake_sdk}):
            model = AnthropicModel("claude-opus-5-6")
            create.side_effect = TypeError("Could not resolve authentication method. Expected one of api_key")
            with self.assertRaisesRegex(MissingCredentialsError, "ANTHROPIC_API_KEY"):
                model.complete("sys", "hi", 100)
            create.side_effect = TypeError("unexpected keyword argument")
            with self.assertRaisesRegex(TypeError, "unexpected keyword"):
                model.complete("sys", "hi", 100)
        self.assertIn("MissingCredentialsError", FATAL_ERRORS)


if __name__ == "__main__":
    unittest.main()
