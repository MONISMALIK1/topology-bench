"""The four topologies. Each one gets the task prompt and a Tracer, and returns an Outcome.

Every system prompt starts with "ROLE: <name>" so traces and the fake model can tell
the roles apart. All topologies use the same model through the same Tracer, so their
call counts and tokens are measured identically.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from topobench.answers import ANSWER_FORMAT, extract_answer

Call = Callable[..., str]  # Tracer: (system, prompt, max_tokens) -> text
Same = Callable[[str | None, str | None], bool]  # do two answers mean the same thing?


def _exact(a: str | None, b: str | None) -> bool:
    return a is not None and a == b


@dataclass
class Outcome:
    answer: str | None
    notes: list[str] = field(default_factory=list)


@dataclass
class Single:
    max_tokens: int = 8000
    name: str = "single"

    def run(self, problem: str, call: Call, same: Same = _exact) -> Outcome:
        system = "ROLE: solver\nYou solve multi-step problems carefully. " + ANSWER_FORMAT
        return Outcome(extract_answer(call(system, problem, self.max_tokens)))


@dataclass
class Pipeline:
    """planner -> solver -> checker, each seeing only what the previous stage wrote."""

    max_tokens: int = 8000
    name: str = "pipeline"

    def run(self, problem: str, call: Call, same: Same = _exact) -> Outcome:
        plan = call(
            "ROLE: planner\nYou write a numbered plan of the steps needed to solve a problem. "
            "Do not carry out the steps and do not give an answer.",
            f"Problem:\n{problem}", self.max_tokens,
        )
        work = call(
            "ROLE: solver\nYou carry out a given plan exactly, showing each intermediate result. " + ANSWER_FORMAT,
            f"Problem:\n{problem}\n\nPlan:\n{plan}", self.max_tokens,
        )
        checked = call(
            "ROLE: checker\nYou check a worked solution step by step against the original problem, "
            "fix any mistake, and state the final answer. " + ANSWER_FORMAT,
            f"Problem:\n{problem}\n\nWorked solution:\n{work}", self.max_tokens,
        )
        answer = extract_answer(checked)
        if answer is None:
            return Outcome(extract_answer(work), ["checker_gave_no_answer"])
        return Outcome(answer)


def parse_subtasks(text: str, limit: int) -> list[str] | None:
    """First JSON array of non-empty strings in the text, cut to `limit`; None if there is none."""
    decoder = json.JSONDecoder()
    text = text or ""
    for start in (m.start() for m in re.finditer(r"\[", text)):
        try:
            items, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(items, list):
            subtasks = [s.strip() for s in items if isinstance(s, str) and s.strip()]
            if subtasks:
                return subtasks[:limit]
    return None


@dataclass
class Orchestrator:
    """A lead splits the problem, workers solve subtasks in parallel, the lead combines."""

    max_subtasks: int = 3
    max_tokens: int = 8000
    name: str = "orchestrator"

    def run(self, problem: str, call: Call, same: Same = _exact) -> Outcome:
        notes = []
        plan = call(
            f"ROLE: lead-decompose\nYou split a problem into 2 to {self.max_subtasks} smaller subtasks "
            "that workers can solve independently. Reply with only a JSON array of strings, one per subtask.",
            f"Problem:\n{problem}", self.max_tokens,
        )
        subtasks = parse_subtasks(plan, self.max_subtasks)
        if subtasks is None:
            subtasks = ["Solve the whole problem."]
            notes.append("decompose_fallback")

        def work(subtask: str) -> str:
            return call(
                "ROLE: worker\nYou solve one subtask of a larger problem and report your result clearly. "
                "A partial result is fine if the subtask is only part of the problem.",
                f"Full problem:\n{problem}\n\nYour subtask:\n{subtask}", self.max_tokens,
            )

        with ThreadPoolExecutor(max_workers=len(subtasks)) as pool:
            results = list(pool.map(work, subtasks))
        report = "\n\n".join(
            f"{i}. Subtask: {s}\nResult:\n{r}" for i, (s, r) in enumerate(zip(subtasks, results), 1)
        )
        final = call(
            "ROLE: lead-synthesize\nYou combine your workers' results into the final solution. "
            "Check their work against the problem; workers can be wrong. " + ANSWER_FORMAT,
            f"Problem:\n{problem}\n\nWorker results:\n{report}", self.max_tokens,
        )
        return Outcome(extract_answer(final), notes)


@dataclass
class Debate:
    """Debaters answer, revise after seeing each other, and a judge decides if they still disagree."""

    debaters: int = 2
    rounds: int = 2
    max_tokens: int = 8000
    name: str = "debate"

    def __post_init__(self) -> None:
        if self.debaters < 2 or self.rounds < 0:
            raise ValueError("debate needs at least 2 debaters and 0 or more rounds")

    def _parallel(self, fn: Callable[[int], str]) -> list[str]:
        with ThreadPoolExecutor(max_workers=self.debaters) as pool:
            return list(pool.map(fn, range(self.debaters)))

    @staticmethod
    def _agreed(replies: list[str], same: Same) -> str | None:
        """The shared answer if every debater gives the same one, judged by `same`."""
        answers = [extract_answer(r) for r in replies]
        first = answers[0]
        if first is not None and all(same(first, a) for a in answers[1:]):
            return first
        return None

    def run(self, problem: str, call: Call, same: Same = _exact) -> Outcome:
        replies = self._parallel(lambda i: call(
            f"ROLE: debater\nYou are debater {i + 1}. Solve the problem independently. " + ANSWER_FORMAT,
            f"Problem:\n{problem}", self.max_tokens,
        ))
        for round_no in range(self.rounds + 1):
            agreed = self._agreed(replies, same)
            if agreed is not None:
                return Outcome(agreed, [f"agreed_after_round_{round_no}"])
            if round_no == self.rounds:
                break
            previous = replies

            def revise(i: int) -> str:
                others = "\n\n".join(f"Debater {j + 1}:\n{r}" for j, r in enumerate(previous) if j != i)
                return call(
                    f"ROLE: debater-revise\nYou are debater {i + 1}. Point out any errors in the other "
                    "solutions or in your own, then give your updated answer. " + ANSWER_FORMAT,
                    f"Problem:\n{problem}\n\nYour previous solution:\n{previous[i]}\n\nOther solutions:\n{others}",
                    self.max_tokens,
                )

            replies = self._parallel(revise)
        listing = "\n\n".join(f"Debater {j + 1}:\n{r}" for j, r in enumerate(replies))
        verdict = call(
            "ROLE: judge\nYou are given a problem and the final solutions of several debaters. Check them "
            "and decide the correct answer; it may differ from all of them. " + ANSWER_FORMAT,
            f"Problem:\n{problem}\n\nSolutions:\n{listing}", self.max_tokens,
        )
        return Outcome(extract_answer(verdict), ["judge_decided"])


TOPOLOGIES = {"single": Single, "pipeline": Pipeline, "orchestrator": Orchestrator, "debate": Debate}


def build(name: str, max_tokens: int = 8000, **options: int):
    """Build a topology by name. Options meant for other topologies are ignored;
    an option that no topology takes is an error, so typos are caught."""
    if name not in TOPOLOGIES:
        raise ValueError(f"unknown topology {name!r}; choose from {sorted(TOPOLOGIES)}")
    known = {k for c in TOPOLOGIES.values() for k in c.__dataclass_fields__} - {"name", "max_tokens"}
    unknown = set(options) - known
    if unknown:
        raise ValueError(f"unknown topology option(s): {sorted(unknown)}")
    cls = TOPOLOGIES[name]
    accepted = {k: v for k, v in options.items() if k in cls.__dataclass_fields__ and k != "name"}
    return cls(max_tokens=max_tokens, **accepted)
