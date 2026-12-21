import threading
import unittest

from topobench import topologies
from topobench.answers import same_answer
from topobench.models import ScriptedModel, Tracer

PROBLEM = "What is 2 + 2?"


def roles_model(replies: dict[str, str], log: list[str] | None = None) -> ScriptedModel:
    """Reply by the ROLE named on the first line of the system prompt."""
    lock = threading.Lock()

    def reply(system: str, prompt: str) -> str:
        role = system.splitlines()[0].removeprefix("ROLE: ")
        if log is not None:
            with lock:
                log.append(role)
        value = replies.get(role, "<answer>4</answer>")
        return value(system, prompt) if callable(value) else value

    return ScriptedModel(reply)


class SingleAndPipelineTest(unittest.TestCase):
    def test_single_one_call(self):
        tracer = Tracer(roles_model({}))
        outcome = topologies.Single().run(PROBLEM, tracer)
        self.assertEqual((outcome.answer, tracer.calls), ("4", 1))
        self.assertGreater(tracer.input_tokens, 0)
        self.assertEqual(tracer.stop_reasons, ["end_turn"])

    def test_pipeline_three_calls_in_order(self):
        log = []
        tracer = Tracer(roles_model({"planner": "1. add", "checker": "<answer>5</answer>"}, log))
        outcome = topologies.Pipeline().run(PROBLEM, tracer)
        self.assertEqual(log, ["planner", "solver", "checker"])
        self.assertEqual(outcome.answer, "5")  # the checker's answer wins

    def test_pipeline_falls_back_to_solver(self):
        tracer = Tracer(roles_model({"checker": "looks fine"}))
        outcome = topologies.Pipeline().run(PROBLEM, tracer)
        self.assertEqual(outcome.answer, "4")
        self.assertIn("checker_gave_no_answer", outcome.notes)


class OrchestratorTest(unittest.TestCase):
    def test_calls_two_plus_subtasks(self):
        log = []
        model = roles_model({"lead-decompose": 'Sure: ["a", "b", "c", "d"]', "worker": "partial"}, log)
        tracer = Tracer(model)
        outcome = topologies.Orchestrator(max_subtasks=3).run(PROBLEM, tracer)
        self.assertEqual(tracer.calls, 2 + 3)  # capped at max_subtasks
        self.assertEqual(log.count("worker"), 3)
        self.assertEqual(outcome.answer, "4")

    def test_malformed_decomposition_falls_back(self):
        tracer = Tracer(roles_model({"lead-decompose": "I would split it in two."}))
        outcome = topologies.Orchestrator().run(PROBLEM, tracer)
        self.assertIn("decompose_fallback", outcome.notes)
        self.assertEqual(tracer.calls, 3)

    def test_parse_subtasks(self):
        self.assertEqual(topologies.parse_subtasks('["x", " ", 3, "y"]', 5), ["x", "y"])
        self.assertEqual(topologies.parse_subtasks('["a", "b"]\n\nSee step [2]', 5), ["a", "b"])
        self.assertEqual(topologies.parse_subtasks('Step [1] first. ["a"]', 5), ["a"])
        self.assertIsNone(topologies.parse_subtasks("[not json]", 3))
        self.assertIsNone(topologies.parse_subtasks('{"a": 1}', 3))
        self.assertIsNone(topologies.parse_subtasks("[]", 3))


class DebateTest(unittest.TestCase):
    def test_agreement_stops_early(self):
        tracer = Tracer(roles_model({}))
        outcome = topologies.Debate(debaters=2, rounds=2).run(PROBLEM, tracer)
        self.assertEqual((outcome.answer, tracer.calls), ("4", 2))
        self.assertIn("agreed_after_round_0", outcome.notes)

    def test_equivalent_answers_count_as_agreement(self):
        def debater(system, prompt):
            return "<answer>FF</answer>" if "debater 1" in system else "<answer>ff</answer>"

        tracer = Tracer(roles_model({"debater": debater}))
        outcome = topologies.Debate(rounds=2).run(PROBLEM, tracer, same=same_answer("text_ci"))
        self.assertEqual(tracer.calls, 2)
        self.assertEqual(outcome.answer, "FF")

        def numbers(system, prompt):
            return "<answer>1,234</answer>" if "debater 1" in system else "<answer>1234</answer>"

        tracer = Tracer(roles_model({"debater": numbers}))
        topologies.Debate(rounds=2).run(PROBLEM, tracer, same=same_answer("int"))
        self.assertEqual(tracer.calls, 2)

    def test_disagreement_goes_to_judge(self):
        def debater(system, prompt):
            return "<answer>4</answer>" if "debater 1" in system else "<answer>5</answer>"

        log = []
        model = roles_model({"debater": debater, "debater-revise": debater, "judge": "<answer>4</answer>"}, log)
        tracer = Tracer(model)
        outcome = topologies.Debate(debaters=2, rounds=2).run(PROBLEM, tracer)
        self.assertEqual(tracer.calls, 2 + 2 * 2 + 1)
        self.assertEqual(log[-1], "judge")
        self.assertEqual(outcome.answer, "4")

    def test_revision_reaches_agreement(self):
        model = roles_model({
            "debater": lambda s, p: "<answer>4</answer>" if "debater 1" in s else "<answer>5</answer>",
            "debater-revise": "<answer>4</answer>",
        })
        tracer = Tracer(model)
        outcome = topologies.Debate(rounds=2).run(PROBLEM, tracer)
        self.assertEqual(tracer.calls, 4)
        self.assertIn("agreed_after_round_1", outcome.notes)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            topologies.Debate(debaters=1)


class BuildTest(unittest.TestCase):
    def test_build_passes_only_accepted_options(self):
        debate = topologies.build("debate", max_tokens=100, rounds=1, max_subtasks=9)
        self.assertEqual((debate.rounds, debate.max_tokens), (1, 100))
        self.assertEqual(topologies.build("orchestrator", rounds=1, max_subtasks=2).max_subtasks, 2)
        with self.assertRaises(ValueError):
            topologies.build("mesh")
        with self.assertRaisesRegex(ValueError, "rouds"):
            topologies.build("debate", rouds=3)


if __name__ == "__main__":
    unittest.main()
