"""Seeded multi-step tasks whose answers are computed by code, plus JSON import/export.

Every family builds the task and its answer from the same random choices, so the
expected answer is known to be right. Difficulty controls the number of steps.
"""

from __future__ import annotations

import datetime as dt
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from topobench.answers import parse_int

KINDS = ("int", "exact", "text_ci")
DIFFICULTIES = ("easy", "medium", "hard")


@dataclass(frozen=True)
class Task:
    id: str
    family: str
    difficulty: str
    prompt: str
    answer: str
    kind: str

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"task {self.id}: kind must be one of {KINDS}, got {self.kind!r}")
        if not self.prompt.strip() or not self.answer.strip():
            raise ValueError(f"task {self.id}: prompt and answer must be non-empty")
        if self.kind == "int" and parse_int(self.answer) is None:
            raise ValueError(f"task {self.id}: kind is int but the answer {self.answer!r} is not an integer")


# --- pure answer functions (tested directly) ---------------------------------

def apply_ops(start: int, ops: list[tuple[str, int]]) -> int:
    value = start
    for op, n in ops:
        if op == "add":
            value += n
        elif op == "subtract":
            value -= n
        elif op == "multiply":
            value *= n
        else:
            raise ValueError(f"unknown op {op}")
    return value


def list_answer(nums: list[int], k: int) -> int:
    unique = list(dict.fromkeys(nums))  # drops duplicates, keeps first-occurrence order
    odd_desc = sorted((n for n in unique if n % 2), reverse=True)
    return sum(odd_desc[:k])


def to_base(n: int, base: int) -> str:
    if not 2 <= base <= 16:
        raise ValueError("base must be 2..16")
    digits = "0123456789abcdef"
    if n == 0:
        return "0"
    out = []
    while n:
        n, r = divmod(n, base)
        out.append(digits[r])
    return "".join(reversed(out))


STRING_OPS = {
    "reverse the order of the words": lambda w: w[::-1],
    "reverse the letters of every word": lambda w: [x[::-1] for x in w],
    "uppercase every second word (the 2nd, 4th, and so on)": lambda w: [x.upper() if i % 2 else x for i, x in enumerate(w)],
    "replace every vowel (a, e, i, o, u, either case) with *": lambda w: ["".join("*" if c in "aeiouAEIOU" else c for c in x) for x in w],
    # '*' sorts before every letter (ASCII order); the prompt says so, to keep the answer unambiguous.
    "sort the words alphabetically, ignoring case, with * coming before every letter": lambda w: sorted(w, key=str.lower),
}


def apply_string_ops(words: list[str], ops: list[str]) -> str:
    for op in ops:
        words = STRING_OPS[op](words)
    return " ".join(words)


# --- generators ---------------------------------------------------------------

_STEPS = {"easy": 3, "medium": 6, "hard": 10}
_NAMES = ["Aisha", "Omar", "Lena", "Ravi", "Mei"]
_WORDS = ["falcon", "desert", "harbor", "lantern", "orbit", "spice", "tide", "marble", "cedar", "ember"]


def _arith(rng: random.Random, difficulty: str) -> tuple[str, str, str]:
    start = rng.randint(2, 50)
    ops = []
    for _ in range(_STEPS[difficulty]):
        op = rng.choice(["add", "subtract", "multiply"])
        ops.append((op, rng.randint(2, 9) if op == "multiply" else rng.randint(1, 99)))
    words = {"add": "add", "subtract": "subtract", "multiply": "multiply by"}
    steps = "; ".join(f"{words[op]} {n}" for op, n in ops)
    return f"Start with {start}. Then, in order: {steps}. What is the result?", str(apply_ops(start, ops)), "int"


def _lists(rng: random.Random, difficulty: str) -> tuple[str, str, str]:
    size = {"easy": 8, "medium": 15, "hard": 30}[difficulty]
    nums = [rng.randint(1, 60) for _ in range(size)]
    prompt = (
        f"Take the list {nums}. Remove duplicates, keeping the first occurrence of each value. "
        "Keep only the odd numbers. Sort them in descending order. "
        "What is the sum of the first 3 numbers (or of all of them, if fewer than 3 remain)?"
    )
    return prompt, str(list_answer(nums, 3)), "int"


def _dates(rng: random.Random, difficulty: str) -> tuple[str, str, str]:
    start = dt.date(2000, 1, 1) + dt.timedelta(days=rng.randint(0, 11000))
    add = rng.randint(10, {"easy": 100, "medium": 1000, "hard": 10000}[difficulty])
    prompt = f"Start from the date {start.isoformat()}. Add {add} days."
    end = start + dt.timedelta(days=add)
    if difficulty == "hard":
        sub = rng.randint(10, 5000)
        prompt += f" Then subtract {sub} days."
        end -= dt.timedelta(days=sub)
    return prompt + " Give the resulting date as YYYY-MM-DD.", end.isoformat(), "exact"


def _n_apples(n: int) -> str:
    return f"{n} apple" if n == 1 else f"{n} apples"


def _apples(rng: random.Random, difficulty: str) -> tuple[str, str, str]:
    people = rng.sample(_NAMES, 3)
    state = {p: rng.randint(3, 20) for p in people}
    lines = [f"{p} has {_n_apples(n)}." for p, n in state.items()]
    for _ in range(_STEPS[difficulty]):
        kind = rng.choice(["give", "double", "eat"])
        a = rng.choice(people)
        if kind == "double":
            state[a] *= 2
            lines.append(f"{a} doubles the number of apples they have.")
        elif state[a] == 0:
            state[a] += 5
            lines.append(f"{a} picks 5 apples.")
        else:
            n = rng.randint(1, state[a])
            state[a] -= n
            if kind == "give":
                b = rng.choice([p for p in people if p != a])
                state[b] += n
                lines.append(f"{a} gives {_n_apples(n)} to {b}.")
            else:
                lines.append(f"{a} eats {_n_apples(n)}.")
    target = rng.choice(people)
    return " ".join(lines) + f" How many apples does {target} have at the end?", str(state[target]), "int"


def _strings(rng: random.Random, difficulty: str) -> tuple[str, str, str]:
    count = {"easy": 4, "medium": 6, "hard": 8}[difficulty]
    words = rng.sample(_WORDS, count)
    ops = [rng.choice(list(STRING_OPS)) for _ in range({"easy": 2, "medium": 3, "hard": 5}[difficulty])]
    prompt = (
        f"Start with the words: {' '.join(words)}. Apply these steps in order: "
        + "; then ".join(ops)
        + ". Give the final words separated by single spaces."
    )
    return prompt, apply_string_ops(words, ops), "exact"


def _bases(rng: random.Random, difficulty: str) -> tuple[str, str, str]:
    if difficulty == "easy":
        n, base = rng.randint(16, 255), 2
        return f"Convert the decimal number {n} to base {base}. Give only the digits.", to_base(n, base), "text_ci"
    if difficulty == "medium":
        n, base = rng.randint(1000, 99999), rng.randint(3, 9)
        return f"Convert the decimal number {n} to base {base}. Give only the digits.", to_base(n, base), "text_ci"
    n = rng.randint(10**6, 10**9)
    src, dst = rng.randint(3, 9), rng.randint(11, 16)
    prompt = (
        f"The number {to_base(n, src)} is written in base {src}. Write it in base {dst}, "
        "using the letters a-f for digits above 9. Give only the digits."
    )
    return prompt, to_base(n, dst), "text_ci"


FAMILIES = {
    "arithmetic": _arith,
    "lists": _lists,
    "dates": _dates,
    "word-problem": _apples,
    "strings": _strings,
    "bases": _bases,
}


def build_suite(seed: int = 0, per_family: int = 2, difficulties: tuple[str, ...] = DIFFICULTIES,
                families: tuple[str, ...] | None = None) -> list[Task]:
    """Deterministic. Each task has its own random stream, so a task id names the same task
    whatever per_family, families or difficulties are chosen."""
    chosen = families or tuple(FAMILIES)
    unknown = set(chosen) - set(FAMILIES) or set(difficulties) - set(DIFFICULTIES)
    if unknown:
        raise ValueError(f"unknown family or difficulty: {sorted(unknown)}")
    if per_family < 1 or not difficulties:
        raise ValueError("per_family must be at least 1 and difficulties must not be empty")
    tasks = []
    for family in chosen:
        for difficulty in difficulties:
            for i in range(per_family):
                rng = random.Random(f"{seed}:{family}:{difficulty}:{i}")
                prompt, answer, kind = FAMILIES[family](rng, difficulty)
                tasks.append(Task(f"{family}-{difficulty}-{i}", family, difficulty, prompt, answer, kind))
    return tasks


def save_tasks(tasks: list[Task], path: Path) -> None:
    path.write_text(json.dumps([asdict(t) for t in tasks], indent=2) + "\n")


def load_tasks(path: Path) -> list[Task]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of tasks")
    tasks = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: item {i} is not an object")
        missing = {"id", "prompt", "answer", "kind"} - item.keys()
        if missing:
            raise ValueError(f"{path}: item {i} is missing {sorted(missing)}")
        tasks.append(Task(
            id=str(item["id"]), family=str(item.get("family", "custom")),
            difficulty=str(item.get("difficulty", "custom")), prompt=str(item["prompt"]),
            answer=str(item["answer"]), kind=str(item["kind"]),
        ))
    ids = [t.id for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: task ids must be unique")
    return tasks
