"""End-to-end check of every generator: parse the prompt text a model would see and
recompute the answer independently of the code that generated it."""

import ast
import datetime as dt
import re
import unittest

from topobench import tasks


def recompute(t: tasks.Task) -> str:
    p = t.prompt
    if t.family == "arithmetic":
        m = re.match(r"Start with (-?\d+)\. Then, in order: (.*)\. What is the result\?", p)
        value = int(m.group(1))
        for step in m.group(2).split("; "):
            words = step.split()
            n = int(words[-1])
            value = {"add": value + n, "subtract": value - n, "multiply": value * n}[words[0]]
        return str(value)
    if t.family == "lists":
        nums = ast.literal_eval(re.search(r"\[.*?\]", p).group(0))
        unique = []
        for x in nums:
            if x not in unique:
                unique.append(x)
        return str(sum(sorted((x for x in unique if x % 2 == 1), reverse=True)[:3]))
    if t.family == "dates":
        d = dt.date.fromisoformat(re.search(r"\d{4}-\d\d-\d\d", p).group(0))
        d += dt.timedelta(days=int(re.search(r"Add (\d+) days", p).group(1)))
        sub = re.search(r"subtract (\d+) days", p)
        if sub:
            d -= dt.timedelta(days=int(sub.group(1)))
        return d.isoformat()
    if t.family == "word-problem":
        state = {}
        for sentence in re.split(r"(?<=\.) ", p):
            if m := re.match(r"(\w+) has (\d+) apples?\.$", sentence):
                state[m[1]] = int(m[2])
            elif m := re.match(r"(\w+) gives (\d+) apples? to (\w+)\.$", sentence):
                state[m[1]] -= int(m[2])
                state[m[3]] += int(m[2])
                assert state[m[1]] >= 0, sentence
            elif m := re.match(r"(\w+) eats (\d+) apples?\.$", sentence):
                state[m[1]] -= int(m[2])
                assert state[m[1]] >= 0, sentence
            elif m := re.match(r"(\w+) doubles", sentence):
                state[m[1]] *= 2
            elif m := re.match(r"(\w+) picks 5 apples\.$", sentence):
                state[m[1]] += 5
            elif m := re.match(r"How many apples does (\w+) have", sentence):
                return str(state[m[1]])
            else:
                raise AssertionError(f"unparsed sentence: {sentence}")
    if t.family == "strings":
        words = re.search(r"Start with the words: (.*?)\. Apply", p).group(1).split()
        for op in re.search(r"steps in order: (.*)\. Give", p).group(1).split("; then "):
            if op.startswith("reverse the order"):
                words = words[::-1]
            elif op.startswith("reverse the letters"):
                words = [w[::-1] for w in words]
            elif op.startswith("uppercase"):
                words = [w.upper() if i % 2 else w for i, w in enumerate(words)]
            elif op.startswith("replace"):
                words = ["".join("*" if c in "aeiouAEIOU" else c for c in w) for w in words]
            elif op.startswith("sort"):
                assert "* coming before every letter" in op, op
                words = sorted(words, key=lambda w: w.lower().replace("*", "\x00"))
            else:
                raise AssertionError(f"unknown op: {op}")
        return " ".join(words)
    if t.family == "bases":
        if m := re.search(r"The number (\w+) is written in base (\d+)\. Write it in base (\d+)", p):
            n, base = int(m[1], int(m[2])), int(m[3])
        else:
            m = re.search(r"number (\d+) to base (\d+)", p)
            n, base = int(m[1]), int(m[2])
        out = ""
        while n:
            out = "0123456789abcdef"[n % base] + out
            n //= base
        return out or "0"
    raise AssertionError(f"no checker for family {t.family}")


class GeneratorEndToEndTest(unittest.TestCase):
    def test_answers_match_prompt_text(self):
        checked = 0
        for seed in range(25):
            for t in tasks.build_suite(seed=seed, per_family=2):
                with self.subTest(seed=seed, task=t.id):
                    self.assertEqual(recompute(t), t.answer)
                checked += 1
        self.assertEqual(checked, 25 * len(tasks.FAMILIES) * 3 * 2)


if __name__ == "__main__":
    unittest.main()
