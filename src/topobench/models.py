"""Model backends and the call tracer every topology runs through.

A backend only has to turn (system, prompt) into a Completion. Topologies never
talk to a backend directly: they get a Tracer, which counts calls, tokens and
stop reasons so every topology is measured the same way.
"""

from __future__ import annotations

import hashlib
import random
import re
import threading
from dataclasses import dataclass, field
from typing import Callable, Protocol


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str = "end_turn"


class Model(Protocol):
    name: str

    def complete(self, system: str, prompt: str, max_tokens: int) -> Completion: ...


@dataclass
class Tracer:
    """Wraps a model and records usage. Safe to share between threads."""

    model: Model
    calls: int = 0  # calls that returned
    failed_calls: int = 0  # calls that raised; any tokens they used are not reported back
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reasons: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __call__(self, system: str, prompt: str, max_tokens: int = 4096) -> str:
        try:
            completion = self.model.complete(system, prompt, max_tokens)
        except Exception:
            with self._lock:
                self.failed_calls += 1
            raise
        with self._lock:
            self.calls += 1
            self.input_tokens += completion.input_tokens
            self.output_tokens += completion.output_tokens
            self.stop_reasons.append(completion.stop_reason)
        return completion.text


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class ScriptedModel:
    """Test double: a function decides the reply to each (system, prompt)."""

    name = "scripted"

    def __init__(self, reply: Callable[[str, str], str]):
        self._reply = reply

    def complete(self, system: str, prompt: str, max_tokens: int) -> Completion:
        text = self._reply(system, prompt)
        return Completion(text, _approx_tokens(system + prompt), _approx_tokens(text))


class FakeModel:
    """Offline model for plumbing checks. Its numbers mean nothing about real models.

    It knows the expected answers of the tasks it is given, finds which task a prompt
    is about, and answers correctly with probability `accuracy`. The choice is seeded
    by a hash of the prompt, so results do not depend on thread scheduling. The same
    prompt always gets the same reply, so --repeats only duplicates fake rows.
    """

    name = "fake"

    def __init__(self, answers: dict[str, str], accuracy: float = 0.8, seed: int = 0):
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError("accuracy must be between 0 and 1")
        self._answers = answers
        self._accuracy = accuracy
        self._seed = seed

    def _rng(self, system: str, prompt: str) -> random.Random:
        digest = hashlib.sha256(f"{self._seed}|{system}|{prompt}".encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def complete(self, system: str, prompt: str, max_tokens: int) -> Completion:
        rng = self._rng(system, prompt)
        if "ROLE: lead-decompose" in system:
            text = '["Work out the first half of the steps.", "Finish the remaining steps."]'
        else:
            expected = next((a for t, a in self._answers.items() if t in prompt), None)
            if expected is None:
                text = "I could not find the task. <answer>unknown</answer>"
            elif rng.random() < self._accuracy:
                text = f"Working it through step by step. <answer>{expected}</answer>"
            else:
                text = f"Working it through step by step. <answer>{_corrupt(expected)}</answer>"
        return Completion(text, _approx_tokens(system + prompt), _approx_tokens(text))


def _corrupt(answer: str) -> str:
    if re.fullmatch(r"-?\d+", answer):
        return str(int(answer) + 1)
    return answer + "x"


# Errors that will hit every remaining run the same way: stop the benchmark instead.
# BadRequestError (400) is here because it almost always means a bad setting, such as an
# invalid --max-tokens or effort for the model; benchmark prompts are far below any limit.
FATAL_ERRORS = {"MissingCredentialsError", "AuthenticationError", "PermissionDeniedError", "NotFoundError",
                "BadRequestError"}

# Transient failures that are not the topology's fault (after the SDK's retries ran out).
TRANSIENT_ERRORS = {"RateLimitError", "InternalServerError", "OverloadedError", "ServiceUnavailableError",
                    "APIConnectionError", "APITimeoutError"}


def error_kind(exc: BaseException) -> str:
    """'infrastructure' for rate limits, server errors and network failures; 'internal' otherwise."""
    if isinstance(exc, (ConnectionError, TimeoutError)) or type(exc).__name__ in TRANSIENT_ERRORS:
        return "infrastructure"
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status >= 500:
        return "infrastructure"
    return "internal"


class MissingCredentialsError(RuntimeError):
    """No API key or sign-in was found, so no call can succeed."""


class AnthropicModel:
    """Claude through the official SDK. The SDK is imported only when this is built."""

    def __init__(self, model: str = "claude-opus-5-6", effort: str = "medium", timeout: float = 600.0,
                 max_retries: int = 6):
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError(
                "The anthropic package is not installed. Run: pip install 'topobench[anthropic]'"
            ) from exc
        self.name = model
        self._effort = effort
        # Credentials resolve from the environment (ANTHROPIC_API_KEY or `ant auth login`).
        # Extra retries (SDK default is 2): multi-call topologies hit rate limits more often,
        # and a transient 429/529 should not count against them as a wrong answer.
        self._client = anthropic.Anthropic(timeout=timeout, max_retries=max_retries)

    def complete(self, system: str, prompt: str, max_tokens: int) -> Completion:
        try:
            response = self._client.messages.create(
                model=self.name,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                # Set explicitly: defaults differ between models, and the benchmark
                # must record what it ran with.
                output_config={"effort": self._effort},
            )
        except TypeError as exc:
            # The SDK reports missing credentials as a plain TypeError on the first call.
            if "authentication method" not in str(exc):
                raise
            raise MissingCredentialsError("no Claude API credentials found; set ANTHROPIC_API_KEY "
                                          "or run `ant auth login`") from exc
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason or "unknown",
        )
