"""Pull the final answer out of a reply and compare it with the expected one."""

from __future__ import annotations

import re

_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)

ANSWER_FORMAT = "End your reply with the final answer alone inside <answer></answer> tags."


def extract_answer(text: str) -> str | None:
    """The last <answer>...</answer> in the text, stripped; None if there is none."""
    matches = _ANSWER_TAG.findall(text or "")
    if not matches:
        return None
    return matches[-1].strip()


def _as_int(value: str) -> int | None:
    cleaned = value.strip().replace(",", "").replace(" ", "")
    if re.fullmatch(r"[-+]?\d+", cleaned):
        return int(cleaned)
    if re.fullmatch(r"[-+]?\d+\.0+", cleaned):
        return int(cleaned.split(".")[0])  # "12.0" -> 12 without float rounding
    return None


def is_correct(answer: str | None, expected: str, kind: str) -> bool:
    """kind: 'int' numeric equality; 'exact' case-sensitive; 'text_ci' case-insensitive.

    'exact' and 'text_ci' both ignore differences in whitespace.
    """
    if answer is None:
        return False
    if kind == "int":
        got, want = _as_int(answer), _as_int(expected)
        return got is not None and got == want
    got, want = " ".join(answer.split()), " ".join(expected.split())
    if kind == "exact":
        return got == want
    if kind == "text_ci":
        return got.casefold() == want.casefold()
    raise ValueError(f"unknown answer kind: {kind}")
