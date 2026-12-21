import json
import tempfile
import unittest
from pathlib import Path

from topobench import tasks
from topobench.answers import extract_answer, is_correct, parse_int, same_answer


class AnswerFunctionsTest(unittest.TestCase):
    """Expected answers worked out by hand, independent of the generators."""

    def test_apply_ops(self):
        self.assertEqual(tasks.apply_ops(26, [("subtract", 6), ("subtract", 66), ("subtract", 52)]), -98)
        self.assertEqual(tasks.apply_ops(3, [("multiply", 4), ("add", 5)]), 17)
        with self.assertRaises(ValueError):
            tasks.apply_ops(1, [("divide", 2)])

    def test_list_answer(self):
        # unique: 17 4 52 59 36 1 6 -> odd: 17 59 1 -> desc 59 17 1 -> 77
        self.assertEqual(tasks.list_answer([17, 4, 52, 59, 36, 59, 1, 6], 3), 77)
        self.assertEqual(tasks.list_answer([2, 4, 5], 3), 5)  # fewer than 3 odd numbers
        self.assertEqual(tasks.list_answer([2, 4], 3), 0)

    def test_to_base(self):
        self.assertEqual(tasks.to_base(194, 2), "11000010")
        self.assertEqual(tasks.to_base(255, 16), "ff")
        self.assertEqual(tasks.to_base(0, 7), "0")
        with self.assertRaises(ValueError):
            tasks.to_base(5, 17)

    def test_string_ops(self):
        ops = list(tasks.STRING_OPS)
        self.assertEqual(tasks.apply_string_ops(["lantern", "falcon"], [ops[0]]), "falcon lantern")
        self.assertEqual(tasks.apply_string_ops(["abc"], [ops[1]]), "cba")
        self.assertEqual(tasks.apply_string_ops(["ab", "cd", "ef"], [ops[2]]), "ab CD ef")
        self.assertEqual(tasks.apply_string_ops(["Apple", "tea"], [ops[3]]), "*ppl* t**")
        self.assertEqual(tasks.apply_string_ops(["b", "A", "c"], [ops[4]]), "A b c")


class SuiteTest(unittest.TestCase):
    def test_deterministic_for_seed(self):
        self.assertEqual(tasks.build_suite(seed=7), tasks.build_suite(seed=7))
        self.assertNotEqual(tasks.build_suite(seed=7), tasks.build_suite(seed=8))

    def test_shape(self):
        suite = tasks.build_suite(per_family=2)
        self.assertEqual(len(suite), len(tasks.FAMILIES) * 3 * 2)
        self.assertEqual(len({t.id for t in suite}), len(suite))
        self.assertEqual(len({t.prompt for t in suite}), len(suite))

    def test_known_seed_zero_examples(self):
        by_id = {t.id: t for t in tasks.build_suite(seed=0, per_family=1)}
        dates = by_id["dates-easy-0"]
        self.assertIn("2028-10-25", dates.prompt)
        self.assertIn("Add 35 days", dates.prompt)
        self.assertEqual(dates.answer, "2028-11-29")  # Oct 25 + 6 = Oct 31, + 29 = Nov 29

    def test_task_ids_are_stable_across_suite_options(self):
        small = {t.id: t for t in tasks.build_suite(seed=4, per_family=1)}
        large = {t.id: t for t in tasks.build_suite(seed=4, per_family=3)}
        only_lists = {t.id: t for t in tasks.build_suite(seed=4, per_family=2, families=("lists",))}
        self.assertEqual(small["lists-easy-0"], large["lists-easy-0"])
        self.assertEqual(small["lists-easy-0"], only_lists["lists-easy-0"])

    def test_int_task_needs_integer_answer(self):
        with self.assertRaisesRegex(ValueError, "not an integer"):
            tasks.Task("x", "f", "d", "prompt", "seven", "int")

    def test_word_problem_grammar(self):
        for t in tasks.build_suite(seed=3, per_family=5, families=("word-problem",)):
            self.assertNotRegex(t.prompt, r"\b1 apples\b")

    def test_rejects_unknown_family_or_difficulty(self):
        with self.assertRaises(ValueError):
            tasks.build_suite(families=("chess",))
        with self.assertRaises(ValueError):
            tasks.build_suite(difficulties=("extreme",))
        with self.assertRaises(ValueError):
            tasks.build_suite(per_family=0)

    def test_json_round_trip_and_validation(self):
        suite = tasks.build_suite(per_family=1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tasks.json"
            tasks.save_tasks(suite, path)
            self.assertEqual(tasks.load_tasks(path), suite)
            path.write_text(json.dumps([{"id": "a", "prompt": "p", "answer": "1"}]))
            with self.assertRaisesRegex(ValueError, "missing"):
                tasks.load_tasks(path)
            path.write_text(json.dumps([{"id": "a", "prompt": "p", "answer": "1", "kind": "int"}] * 2))
            with self.assertRaisesRegex(ValueError, "unique"):
                tasks.load_tasks(path)
            path.write_text(json.dumps([{"id": "a", "prompt": "p", "answer": "1", "kind": "float"}]))
            with self.assertRaisesRegex(ValueError, "kind"):
                tasks.load_tasks(path)


class AnswerCheckTest(unittest.TestCase):
    def test_extract_last_tag(self):
        self.assertEqual(extract_answer("<answer>1</answer> then <ANSWER> 2 </ANSWER>"), "2")
        self.assertIsNone(extract_answer("no tag here"))
        self.assertIsNone(extract_answer(""))

    def test_int(self):
        self.assertTrue(is_correct("1,234", "1234", "int"))
        self.assertTrue(is_correct("12.0", "12", "int"))
        self.assertTrue(is_correct("123456789012345678.0", "123456789012345678", "int"))
        self.assertFalse(is_correct("12.5", "12", "int"))
        self.assertFalse(is_correct("twelve", "12", "int"))
        self.assertFalse(is_correct(None, "12", "int"))

    def test_int_forgives_formatting(self):
        for answer in ["77.", "77 apples", "$77", "**77**", "`77`", "The answer is 77"]:
            self.assertTrue(is_correct(answer, "77", "int"), answer)
        self.assertTrue(is_correct("\u221298", "-98", "int"))  # Unicode minus
        self.assertFalse(is_correct("from 3 to 77", "77", "int"))  # two numbers: ambiguous
        self.assertEqual(parse_int("1,234,567"), 1234567)
        self.assertEqual(parse_int("1 234"), 1234)
        self.assertEqual(parse_int("Step-98"), 98)
        self.assertEqual(parse_int("-98"), -98)
        self.assertIsNone(parse_int("1,23"))

    def test_text_forgives_wrapping(self):
        self.assertTrue(is_correct("2024-05-02.", "2024-05-02", "exact"))
        self.assertTrue(is_correct("`ab CD`", "ab CD", "exact"))
        self.assertTrue(is_correct("**ab CD**", "ab CD", "exact"))
        self.assertTrue(is_correct("**ff**.", "ff", "text_ci"))
        self.assertTrue(is_correct("`ff`.", "ff", "text_ci"))
        self.assertTrue(is_correct("\"**ff**\".", "ff", "text_ci"))
        self.assertTrue(is_correct("*rb*t c*d*r", "*rb*t c*d*r", "exact"))  # '*' inside answers is kept
        self.assertFalse(is_correct("rb*t c*d*r", "*rb*t c*d*r", "exact"))

    def test_same_answer(self):
        self.assertTrue(same_answer("text_ci")("FF", "ff"))
        self.assertTrue(same_answer("int")("1,234", "1234"))
        self.assertFalse(same_answer("int")("12", "13"))
        self.assertFalse(same_answer("exact")(None, "x"))

    def test_exact_is_case_sensitive(self):
        self.assertTrue(is_correct("ab  CD", "ab CD", "exact"))
        self.assertFalse(is_correct("ab cd", "ab CD", "exact"))

    def test_text_ci(self):
        self.assertTrue(is_correct("FF", "ff", "text_ci"))
        with self.assertRaises(ValueError):
            is_correct("x", "x", "fuzzy")


if __name__ == "__main__":
    unittest.main()
