"""Request pacing for one research run.

Limits come only from Groq's response headers; none are assumed. Use one
``PacedLLM`` for all the model calls of a run, so that a 429 stops them all.
"""

import math
import time
from collections.abc import Callable
from enum import StrEnum

from pydantic import BaseModel

from jurni.core.llm import (
    LLMClient,
    LLMError,
    LLMErrorKind,
    LLMResponse,
    RateLimits,
    Usage,
    schema_json,
)

DEFAULT_MAX_WAIT = 65.0  # seconds
# Used only until the first reply reports how many tokens a prompt really was.
INITIAL_TOKENS_PER_CHAR = 1 / 3


class StopKind(StrEnum):
    RATE_LIMITED = "rate_limited"  # Groq returned 429
    AUTH = "auth"
    QUOTA_EXHAUSTED = "quota_exhausted"  # no requests left
    WAIT_TOO_LONG = "wait_too_long"
    WAIT_UNKNOWN = "wait_unknown"
    REQUEST_TOO_LARGE = "request_too_large"  # this request only


class PacingStop(Exception):
    """A request was not sent."""

    def __init__(self, kind: StopKind, wait: float | None = None) -> None:
        detail = f" (needs {wait:.0f}s)" if wait is not None else ""
        super().__init__(f"Groq request not sent: {kind}{detail}")
        self.kind = kind
        self.wait = wait


class RateLimiter:
    """Decides whether the next request may be sent, waiting at most once.

    Args:
        max_wait: Longest single wait in seconds. A longer one stops the run.
        clock: Monotonic time in seconds.
        sleep: Blocks for the given seconds.
    """

    def __init__(
        self,
        *,
        max_wait: float = DEFAULT_MAX_WAIT,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not (math.isfinite(max_wait) and max_wait >= 0):
            raise ValueError("max_wait must be zero or a positive number")
        self._max_wait = max_wait
        self._clock = clock
        self._sleep = sleep
        self._limits = RateLimits()
        self._seen_at = 0.0
        self._tokens_per_char: float | None = None
        self.stopped: StopKind | None = None

    def estimate(self, prompt_chars: int, max_completion_tokens: int) -> int:
        """Tokens to reserve: the estimated prompt plus the whole output cap.

        The output is not scaled down from past replies, because underestimating
        risks a 429, which ends the run.
        """
        ratio = self._tokens_per_char or INITIAL_TOKENS_PER_CHAR
        return math.ceil(prompt_chars * ratio) + max_completion_tokens

    def acquire(self, tokens: int) -> None:
        """Wait if needed.

        Raises:
            PacingStop: The request must not be sent.
        """
        if self.stopped:
            raise PacingStop(self.stopped)
        limits = self._limits
        if limits.limit_tokens is not None and tokens > limits.limit_tokens:
            raise PacingStop(StopKind.REQUEST_TOO_LARGE)

        elapsed = self._clock() - self._seen_at
        waits = []
        out_of_requests = limits.remaining_requests == 0
        if out_of_requests:
            waits.append(limits.reset_requests)
        if limits.remaining_tokens is not None and tokens > limits.remaining_tokens:
            waits.append(limits.reset_tokens)
        if not waits:
            return

        if None in waits:
            self._stop(
                StopKind.QUOTA_EXHAUSTED if out_of_requests else StopKind.WAIT_UNKNOWN
            )
        wait = max(waits) - elapsed
        if wait > self._max_wait:
            self._stop(
                StopKind.QUOTA_EXHAUSTED if out_of_requests else StopKind.WAIT_TOO_LONG,
                wait,
            )
        if wait > 0:
            self._sleep(wait)
        # The reset time has passed; the next reply gives the real figures.
        self._limits = limits.model_copy(
            update={"remaining_tokens": None, "remaining_requests": None}
        )

    def record(
        self, prompt_chars: int, usage: Usage | None, limits: RateLimits
    ) -> None:
        """Learn from a reply."""
        if usage and prompt_chars > 0:
            ratio = usage.prompt_tokens / prompt_chars
            # The highest ratio seen, so estimates err towards waiting.
            self._tokens_per_char = max(ratio, self._tokens_per_char or 0)
        self.update(limits, used_tokens=usage.total_tokens if usage else 0)

    def update(self, limits: RateLimits, *, used_tokens: int = 0) -> None:
        """Take new header values. Missing ones keep what was known."""
        known = self._limits.model_dump()
        new = limits.model_dump(exclude_none=True)
        if "remaining_tokens" not in new and known["remaining_tokens"] is not None:
            known["remaining_tokens"] = max(known["remaining_tokens"] - used_tokens, 0)
        else:
            self._seen_at = self._clock()
        self._limits = RateLimits(**{**known, **new})

    def block(self, kind: StopKind) -> None:
        """Send nothing more in this run."""
        self.stopped = kind

    def _stop(self, kind: StopKind, wait: float | None = None) -> None:
        self.block(kind)
        raise PacingStop(kind, wait)


class PacedLLM:
    """An ``LLMClient`` that paces every request and stops after a 429."""

    def __init__(self, llm: LLMClient, limiter: RateLimiter) -> None:
        self._llm = llm
        self.limiter = limiter

    def complete(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        max_completion_tokens: int,
    ) -> LLMResponse:
        """Send one request, or none.

        Raises:
            PacingStop: Nothing was sent.
            LLMError: The request was sent and failed. It is not repeated.
        """
        prompt_chars = len(system) + len(user) + len(schema_json(schema))
        self.limiter.acquire(self.limiter.estimate(prompt_chars, max_completion_tokens))
        try:
            response = self._llm.complete(system, user, schema, max_completion_tokens)
        except LLMError as error:
            self.limiter.update(error.rate_limits)
            if error.kind is LLMErrorKind.RATE_LIMITED:
                self.limiter.block(StopKind.RATE_LIMITED)
            elif error.kind is LLMErrorKind.AUTH:
                self.limiter.block(StopKind.AUTH)
            raise
        self.limiter.record(prompt_chars, response.usage, response.rate_limits)
        return response
