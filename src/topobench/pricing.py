"""List prices in USD per million tokens.

Snapshot of Anthropic first-party API prices, checked 2026-12-23. Check current prices
before publishing numbers; override from the CLI with --price-in / --price-out. Raw
token counts are stored with every result, so cost can be recomputed later.
Output tokens include thinking tokens, which are billed as output.
"""

from __future__ import annotations

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-6": (4.00, 20.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    # Haiku 5.5 price applies to prompts up to 100K tokens; benchmark prompts are far smaller.
    "claude-haiku-5-5": (0.10, 0.50),
    "fake": (0.0, 0.0),
    "scripted": (0.0, 0.0),
}


def price_for(model: str, price_in: float | None = None, price_out: float | None = None) -> tuple[float, float] | None:
    """Return (input, output) USD per million tokens, or None if unknown and not overridden."""
    known = PRICES_PER_MTOK.get(model)
    if price_in is not None and price_out is not None:
        return (price_in, price_out)
    if known is None:
        return None
    return (price_in if price_in is not None else known[0], price_out if price_out is not None else known[1])


def cost_usd(input_tokens: int, output_tokens: int, prices: tuple[float, float]) -> float:
    return (input_tokens * prices[0] + output_tokens * prices[1]) / 1_000_000
