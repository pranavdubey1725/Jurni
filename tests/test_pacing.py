"""Offline tests for pacing, with a fake clock and a fake model."""

from typing import Any

import pytest

from jurni.core.llm import (
    LLMError,
    LLMErrorKind,
    LLMResponse,
    RateLimits,
    Usage,
    schema_json,
)
from jurni.core.pacing import PacedLLM, PacingStop, RateLimiter, StopKind
from jurni.schemas.research import ExtractionOutput


class Clock:
    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class FakeLLM:
    def __init__(self, *replies: LLMResponse | LLMError) -> None:
        self.replies = list(replies)
        self.calls = 0

    def complete(self, *args: Any) -> LLMResponse:
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, LLMError):
            raise reply
        return reply


def limits(**values: Any) -> RateLimits:
    return RateLimits(
        **{
            "limit_tokens": 6000,
            "remaining_tokens": 1000,
            "reset_tokens": 30.0,
            "remaining_requests": 10,
            "reset_requests": 600.0,
            **values,
        }
    )


def limiter_with(state: RateLimits | None = None, **options: Any):
    clock = Clock()
    limiter = RateLimiter(clock=clock, sleep=clock.sleep, **options)
    if state:
        limiter.update(state)
    return limiter, clock


def stop(limiter: RateLimiter, tokens: int) -> PacingStop:
    with pytest.raises(PacingStop) as caught:
        limiter.acquire(tokens)
    return caught.value


def test_nothing_is_assumed_before_the_first_reply() -> None:
    limiter, clock = limiter_with()

    limiter.acquire(10**9)

    assert clock.slept == []


def test_enough_tokens_needs_no_wait() -> None:
    limiter, clock = limiter_with(limits())

    limiter.acquire(1000)

    assert clock.slept == []


def test_waits_for_the_rest_of_the_reset_time() -> None:
    limiter, clock = limiter_with(limits())
    clock.now += 12

    limiter.acquire(2000)

    assert clock.slept == [18.0]


def test_no_wait_once_the_reset_has_passed() -> None:
    limiter, clock = limiter_with(limits())
    clock.now += 31

    limiter.acquire(2000)

    assert clock.slept == []


@pytest.mark.parametrize(("max_wait", "allowed"), [(30, True), (29, False)])
def test_maximum_wait_is_configurable(max_wait: float, allowed: bool) -> None:
    limiter, clock = limiter_with(limits(), max_wait=max_wait)

    if allowed:
        limiter.acquire(2000)
        assert clock.slept == [30.0]
    else:
        error = stop(limiter, 2000)
        assert (error.kind, error.wait) == (StopKind.WAIT_TOO_LONG, 30.0)
        assert clock.slept == []
        assert stop(limiter, 1).kind is StopKind.WAIT_TOO_LONG  # run is over


def test_unknown_reset_time_stops() -> None:
    limiter, _ = limiter_with(limits(reset_tokens=None))

    assert stop(limiter, 2000).kind is StopKind.WAIT_UNKNOWN


@pytest.mark.parametrize("reset", [600.0, None])
def test_no_requests_left_stops(reset: float | None) -> None:
    limiter, clock = limiter_with(limits(remaining_requests=0, reset_requests=reset))

    assert stop(limiter, 10).kind is StopKind.QUOTA_EXHAUSTED
    assert clock.slept == []


def test_short_request_reset_is_waited_for() -> None:
    limiter, clock = limiter_with(limits(remaining_requests=0, reset_requests=5.0))

    limiter.acquire(10)

    assert clock.slept == [5.0]


def test_request_larger_than_the_limit_is_refused_but_others_may_follow() -> None:
    limiter, _ = limiter_with(limits())

    assert stop(limiter, 6001).kind is StopKind.REQUEST_TOO_LARGE
    limiter.acquire(500)


@pytest.mark.parametrize("bad", [-1.0, float("inf"), float("nan")])
def test_max_wait_must_be_finite(bad: float) -> None:
    with pytest.raises(ValueError, match="max_wait"):
        RateLimiter(max_wait=bad)


def test_estimate_follows_actual_usage() -> None:
    limiter, _ = limiter_with()
    assert limiter.estimate(3000, 500) == 1500

    usage = Usage(prompt_tokens=1500, completion_tokens=10, total_tokens=1510)
    limiter.record(3000, usage, RateLimits())
    assert limiter.estimate(3000, 500) == 2000

    lower = Usage(prompt_tokens=300, completion_tokens=10, total_tokens=310)
    limiter.record(3000, lower, RateLimits())
    assert limiter.estimate(3000, 500) == 2000  # keeps the cautious ratio


def test_reply_without_headers_reduces_the_known_allowance() -> None:
    limiter, clock = limiter_with(limits())

    usage = Usage(prompt_tokens=500, completion_tokens=100, total_tokens=600)
    limiter.record(1500, usage, RateLimits())
    limiter.acquire(500)

    assert clock.slept == [30.0]  # only 400 were left


def response(**values: Any) -> LLMResponse:
    return LLMResponse(content="{}", finish_reason="stop", **values)


def ask(paced: PacedLLM, system: str = "s" * 300) -> LLMResponse:
    return paced.complete(system, "u" * 300, ExtractionOutput, 500)


def test_estimate_includes_prompt_and_schema() -> None:
    chars = 600 + len(schema_json(ExtractionOutput))
    tokens = -(-chars // 3) + 500
    state = limits(remaining_tokens=tokens - 1)
    limiter, clock = limiter_with(state)

    ask(PacedLLM(FakeLLM(response()), limiter))

    assert clock.slept == [30.0]


@pytest.mark.parametrize(
    ("kind", "stop_kind"),
    [
        (LLMErrorKind.RATE_LIMITED, StopKind.RATE_LIMITED),
        (LLMErrorKind.AUTH, StopKind.AUTH),
    ],
)
def test_429_or_auth_failure_ends_all_requests(
    kind: LLMErrorKind, stop_kind: StopKind
) -> None:
    llm = FakeLLM(LLMError(kind, 429, retry_after=1.0), response())
    limiter, clock = limiter_with()
    paced = PacedLLM(llm, limiter)

    with pytest.raises(LLMError):
        ask(paced)
    with pytest.raises(PacingStop) as caught:
        ask(paced)

    assert caught.value.kind is stop_kind
    assert llm.calls == 1
    assert clock.slept == []


def test_other_errors_do_not_end_the_run() -> None:
    llm = FakeLLM(LLMError(LLMErrorKind.TIMEOUT), response())
    paced = PacedLLM(llm, limiter_with()[0])

    with pytest.raises(LLMError):
        ask(paced)
    ask(paced)

    assert llm.calls == 2
