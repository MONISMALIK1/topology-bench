"""Pull the final answer out of a reply and compare it with the expected one.

Matching forgives formatting (markdown, a trailing period, units after a number,
thousands separators) so the success rate measures reasoning, not formatting.
The raw extracted answer is stored with every result, so runs can be re-scored.
"""

from __future__ import annotations

import re

_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

ANSWER_FORMAT = "End your reply with the final answer alone inside <answer></answer> tags."


def extract_answer(text: str) -> str | None:
    """The last <answer>...</answer> in the text, stripped; None if there is none."""
    matches = _ANSWER_TAG.findall(text or "")
    if not matches:
        return None
    return matches[-1].strip()


def parse_int(value: str) -> int | None:
    """The single integer in the text, or None if there is not exactly one.

    "1,234" -> 1234, "77." -> 77, "**12** apples" -> 12, "12.0" -> 12, "−98" -> -98,
    but "12.5" and "from 3 to 4" -> None.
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
    """The answer plus copies with common wrapping removed (code ticks, quotes, bold, final period)."""
    base = " ".join(value.split())
    variants = {base}
    for v in list(variants):
        variants.add(v.strip("`'\""))
    for v in list(variants):
        if v.startswith("**") and v.endswith("**") and len(v) > 4:
            variants.add(v[2:-2].strip())
    for v in list(variants):
        if v.endswith("."):
            variants.add(v[:-1].rstrip())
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
