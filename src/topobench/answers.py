"""Pull the final answer out of a reply and compare it with the expected one.

Matching forgives formatting (markdown, a trailing period, units after a number,
thousands separators) so the success rate measures reasoning, not formatting.
The raw extracted answer is stored with every result, so runs can be re-scored.
"""

from __future__ import annotations

import re

_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
# A sign counts only when it is not glued to a word ("Step-98" reads as 98, not -98).
_NUMBER = re.compile(r"(?:(?<![\w-])[-+])?\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<=\d)[, ](?=\d{3}(?!\d))")

ANSWER_FORMAT = "End your reply with the final answer alone inside <answer></answer> tags."


def extract_answer(text: str) -> str | None:
    """The last <answer>...</answer> in the text, stripped; None if there is none."""
    matches = _ANSWER_TAG.findall(text or "")
    if not matches:
        return None
    return matches[-1].strip()


def parse_int(value: str) -> int | None:
    """The single integer in the text, or None if there is not exactly one.

    "1,234" and "1 234" -> 1234, "77." -> 77, "**12** apples" -> 12, "12.0" -> 12,
    "−98" -> -98, but "12.5" and "from 3 to 4" -> None.
    """
    cleaned = _THOUSANDS.sub("", value.replace("\u2212", "-"))
    numbers = _NUMBER.findall(cleaned)
    if len(numbers) != 1:
        return None
    whole, _, fraction = numbers[0].partition(".")
    if fraction.strip("0"):
        return None
    return int(whole)  # no float conversion, so very large values stay exact


def _text_variants(value: str) -> set[str]:
    """The answer plus every copy reachable by removing wrapping (code ticks, quotes, bold,
    a final period) in any order, repeated until nothing new appears."""

    def unwrap(v: str) -> set[str]:
        out = {v.strip("`'\"")}
        if v.startswith("**") and v.endswith("**") and len(v) > 4:
            out.add(v[2:-2].strip())
        if v.endswith("."):
            out.add(v[:-1].rstrip())
        return out - {""}

    variants = {" ".join(value.split())}
    frontier = set(variants)
    while frontier:
        frontier = {u for v in frontier for u in unwrap(v)} - variants
        variants |= frontier
    return variants


def is_correct(answer: str | None, expected: str, kind: str) -> bool:
    """kind: 'int' numeric equality; 'exact' case-sensitive; 'text_ci' case-insensitive.

    'exact' and 'text_ci' ignore whitespace differences and common wrapping.
    """
    if answer is None:
        return False
    if kind == "int":
        got, want = parse_int(answer), parse_int(expected)
        return got is not None and got == want
    want = " ".join(expected.split())
    if kind == "exact":
        return want in _text_variants(answer)
    if kind == "text_ci":
        return want.casefold() in {v.casefold() for v in _text_variants(answer)}
    raise ValueError(f"unknown answer kind: {kind}")


def same_answer(kind: str):
    """A function telling whether two model answers mean the same thing for this kind."""

    def same(a: str | None, b: str | None) -> bool:
        if a is None or b is None:
            return False
        if kind == "int":
            x = parse_int(a)
            return x is not None and x == parse_int(b)
        return is_correct(a, b, kind) or is_correct(b, a, kind)

    return same
