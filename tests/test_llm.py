"""Offline tests for the Groq wrapper. The SDK runs against a fake transport."""

import json
import traceback
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from jurni.core.llm import GroqLLM, LLMError, LLMErrorKind, parse_duration
from jurni.schemas.research import ExtractionOutput

KEY = "fake-groq-key"
HEADERS = {
    "x-ratelimit-limit-requests": "50",
    "x-ratelimit-limit-tokens": "6000",
    "x-ratelimit-remaining-requests": "49",
    "x-ratelimit-remaining-tokens": "5500",
    "x-ratelimit-reset-requests": "14m24s",
    "x-ratelimit-reset-tokens": "4.319s",
}


def completion(content: str | None = "{}", finish: str = "stop") -> dict[str, Any]:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": "openai/gpt-oss-120b",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
    }


def llm_with(
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[GroqLLM, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(record))
    return GroqLLM(SecretStr(KEY), http_client=client), requests


def replying(status: int = 200, **kwargs: Any) -> Callable[..., httpx.Response]:
    return lambda request: httpx.Response(status, **kwargs)


def ask(llm: GroqLLM) -> Any:
    return llm.complete("system text", "user text", ExtractionOutput, 500)


def failure(handler: Callable[[httpx.Request], httpx.Response]) -> LLMError:
    llm, requests = llm_with(handler)
    with pytest.raises(LLMError) as caught:
        ask(llm)

    assert len(requests) == 1  # never retried
    error = caught.value
    assert KEY not in "".join(traceback.format_exception(error)) + repr(error)
    assert error.__context__ is None
    return error


def test_request_settings_and_parsed_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_BASE_URL", "https://elsewhere.example.com")
    llm, requests = llm_with(replying(json=completion('{"a":1}'), headers=HEADERS))

    response = ask(llm)

    (request,) = requests
    assert request.url.host == "api.groq.com"
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    sent = json.loads(request.content)
    assert sent["model"] == "openai/gpt-oss-120b"
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["response_format"]["json_schema"]["schema"]
    assert sent["max_completion_tokens"] == 500
    assert (sent["temperature"], sent["include_reasoning"]) == (0, False)
    assert "tools" not in sent
    assert response.content == '{"a":1}'
    assert response.finish_reason == "stop"
    assert response.usage and response.usage.total_tokens == 220
    limits = response.rate_limits
    assert (limits.limit_tokens, limits.remaining_requests) == (6000, 49)
    assert (limits.reset_requests, limits.reset_tokens) == (864.0, 4.319)


def test_missing_headers_and_empty_content() -> None:
    llm, _ = llm_with(replying(json=completion(None, "length")))

    response = ask(llm)

    assert (response.content, response.finish_reason) == ("", "length")
    assert response.rate_limits.limit_tokens is None


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (400, "bad_request"),
        (401, "auth"),
        (403, "auth"),
        (404, "bad_request"),
        (413, "request_too_large"),
        (422, "bad_request"),
        (429, "rate_limited"),
        (500, "server_error"),
        (503, "server_error"),
    ],
)
def test_error_statuses(status: int, kind: str) -> None:
    body = {"error": {"message": f"echo {KEY}"}}

    error = failure(replying(status, json=body))

    assert (error.kind, error.status_code) == (kind, status)


def test_429_keeps_retry_after_and_headers() -> None:
    headers = {**HEADERS, "retry-after": "7"}

    error = failure(replying(429, json={}, headers=headers))

    assert error.retry_after == 7.0
    assert error.rate_limits.remaining_tokens == 5500


@pytest.mark.parametrize(
    ("raised", "kind"),
    [
        (httpx.ReadTimeout, LLMErrorKind.TIMEOUT),
        (httpx.ConnectError, LLMErrorKind.NETWORK),
    ],
)
def test_transport_failures(
    raised: type[httpx.TransportError], kind: LLMErrorKind
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise raised("boom", request=request)

    assert failure(handler).kind is kind


@pytest.mark.parametrize(
    "reply",
    [
        {"content": b"<html>", "headers": {"content-type": "text/html"}},
        {"content": b"{broken", "headers": {"content-type": "application/json"}},
        {"json": {**completion(), "choices": []}},
    ],
)
def test_malformed_reply(reply: dict[str, Any]) -> None:
    assert failure(replying(**reply)).kind is LLMErrorKind.MALFORMED_RESPONSE


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        ("7", 7.0),
        ("4.319s", 4.319),
        ("14m24s", 864.0),
        ("1h2m3s", 3723.0),
        ("120ms", 0.12),
        ("", None),
        (None, None),
        ("soon", None),
        ("-1s", None),
        ("5s later", None),
    ],
)
def test_parse_duration(value: str | None, seconds: float | None) -> None:
    assert parse_duration(value) == seconds
