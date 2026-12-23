"""Groq structured-output calls: one call is one request, with no retries."""

import json
import re
from enum import StrEnum
from typing import Protocol

import groq
import httpx
from groq.types.chat import ChatCompletion
from pydantic import BaseModel, ConfigDict, SecretStr

from jurni.core.config import GROQ_MODEL

GROQ_BASE_URL = "https://api.groq.com"
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


class LLMErrorKind(StrEnum):
    AUTH = "auth"
    RATE_LIMITED = "rate_limited"
    REQUEST_TOO_LARGE = "request_too_large"
    BAD_REQUEST = "bad_request"  # includes a rejected schema
    SERVER_ERROR = "server_error"
    TIMEOUT = "timeout"
    NETWORK = "network"
    MALFORMED_RESPONSE = "malformed_response"


_STATUS_KINDS = {
    401: LLMErrorKind.AUTH,
    403: LLMErrorKind.AUTH,
    413: LLMErrorKind.REQUEST_TOO_LARGE,
    429: LLMErrorKind.RATE_LIMITED,
}


class RateLimits(BaseModel):
    """Groq's rate-limit headers. ``None`` means the header was not usable."""

    model_config = ConfigDict(frozen=True)

    limit_requests: int | None = None
    limit_tokens: int | None = None
    remaining_requests: int | None = None
    remaining_tokens: int | None = None
    reset_requests: float | None = None  # seconds
    reset_tokens: float | None = None  # seconds


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    content: str
    finish_reason: str
    usage: Usage | None = None
    rate_limits: RateLimits = RateLimits()


class LLMError(Exception):
    """A failed request. Never carries the key or the response body."""

    def __init__(
        self,
        kind: LLMErrorKind,
        status_code: int | None = None,
        retry_after: float | None = None,
        rate_limits: RateLimits | None = None,
    ) -> None:
        status = f" (HTTP {status_code})" if status_code else ""
        super().__init__(f"Groq request failed: {kind}{status}")
        self.kind = kind
        self.status_code = status_code
        self.retry_after = retry_after
        self.rate_limits = rate_limits or RateLimits()


class LLMClient(Protocol):
    def complete(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        max_completion_tokens: int,
    ) -> LLMResponse: ...


def schema_json(schema: type[BaseModel]) -> str:
    """The schema as sent, used to count its share of the prompt."""
    return json.dumps(schema.model_json_schema(), separators=(",", ":"))


def parse_duration(value: str | None) -> float | None:
    """Seconds from a header such as ``4.319s``, ``14m24s``, ``120ms`` or ``7``."""
    if not value:
        return None
    value = value.strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return float(value)
    parts = _DURATION_PART.findall(value)
    if "".join(number + unit for number, unit in parts) != value:
        return None
    return sum(float(number) * _SECONDS[unit] for number, unit in parts)


def _count(value: str | None) -> int | None:
    return int(value) if value and value.isascii() and value.isdigit() else None


def _rate_limits(headers: httpx.Headers) -> RateLimits:
    prefix = "x-ratelimit-"
    return RateLimits(
        limit_requests=_count(headers.get(f"{prefix}limit-requests")),
        limit_tokens=_count(headers.get(f"{prefix}limit-tokens")),
        remaining_requests=_count(headers.get(f"{prefix}remaining-requests")),
        remaining_tokens=_count(headers.get(f"{prefix}remaining-tokens")),
        reset_requests=parse_duration(headers.get(f"{prefix}reset-requests")),
        reset_tokens=parse_duration(headers.get(f"{prefix}reset-tokens")),
    )


class GroqLLM:
    """The fixed Groq model with strict structured output and no tools.

    Args:
        api_key: Groq key.
        timeout: Seconds allowed for each network step.
        http_client: Replaces the SDK's HTTP client, for offline tests.
    """

    def __init__(
        self,
        api_key: SecretStr,
        *,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._client = groq.Groq(
            api_key=api_key.get_secret_value(),
            base_url=GROQ_BASE_URL,  # ignore any GROQ_BASE_URL override
            max_retries=0,
            timeout=timeout,
            http_client=http_client,
        )

    def complete(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        max_completion_tokens: int,
    ) -> LLMResponse:
        """Send one request.

        Raises:
            LLMError: The request failed or the reply was unusable.
        """
        error = None
        try:
            raw = self._client.chat.completions.with_raw_response.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "strict": True,
                        "schema": schema.model_json_schema(),
                    },
                },
                reasoning_effort="low",
                include_reasoning=False,
                temperature=0,
                max_completion_tokens=max_completion_tokens,
            )
            completion = raw.parse()
        except groq.APIStatusError as failed:
            headers = failed.response.headers
            error = LLMError(
                _STATUS_KINDS.get(
                    failed.status_code,
                    LLMErrorKind.SERVER_ERROR
                    if failed.status_code >= 500
                    else LLMErrorKind.BAD_REQUEST,
                ),
                failed.status_code,
                parse_duration(headers.get("retry-after")),
                _rate_limits(headers),
            )
        except groq.APITimeoutError:
            error = LLMError(LLMErrorKind.TIMEOUT)
        except groq.APIConnectionError:
            error = LLMError(LLMErrorKind.NETWORK)
        except (groq.APIError, ValueError):
            error = LLMError(LLMErrorKind.MALFORMED_RESPONSE)
        # Raised outside the except block, so no SDK details are chained.
        if error:
            raise error

        limits = _rate_limits(raw.headers)
        if not isinstance(completion, ChatCompletion) or not completion.choices:
            raise LLMError(LLMErrorKind.MALFORMED_RESPONSE, 200, rate_limits=limits)
        choice = completion.choices[0]
        usage = completion.usage
        return LLMResponse(
            content=choice.message.content or "",
            finish_reason=choice.finish_reason or "",
            usage=Usage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            )
            if usage
            else None,
            rate_limits=limits,
        )
