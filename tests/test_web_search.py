"""Offline tests for the Tavily search tool. Responses and keys are made up."""

import json
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from jurni.tools.web_search import (
    SEARCH_URL,
    SearchError,
    SearchErrorKind,
    TavilySearch,
)

KEY = "fake-tavily-key"
NOW = datetime(2026, 12, 23, 10, 0, tzinfo=UTC)
RESULT = {
    "title": "Example",
    "url": "https://example.com/a",
    "content": "Some text.",
    "score": 0.9,
    "id": "ignored",
}


def search_with(
    handler: Callable[[httpx.Request], httpx.Response],
    **options: Any,
) -> tuple[TavilySearch, list[httpx.Request]]:
    """A search client whose requests never leave the process."""
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(record), **options)
    return TavilySearch(SecretStr(KEY), client=client, clock=lambda: NOW), requests


def replying(status: int = 200, **kwargs: Any) -> Callable[..., httpx.Response]:
    return lambda request: httpx.Response(status, **kwargs)


def failure(
    handler: Callable[[httpx.Request], httpx.Response], **options: Any
) -> SearchError:
    search, requests = search_with(handler, **options)
    with pytest.raises(SearchError) as caught:
        search.search("kyoto")

    assert len(requests) == 1  # never retried
    error = caught.value
    printed = "".join(traceback.format_exception(error)) + repr(error)
    assert KEY not in printed
    assert error.__context__ is None
    return error


def test_request_and_parsed_response() -> None:
    body = {"results": [RESULT], "usage": {"credits": 1}, "request_id": "r-1"}
    search, requests = search_with(replying(json=body))

    response = search.search("  things to do in Kyoto ")

    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == SEARCH_URL
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {
        "query": "things to do in Kyoto",
        "search_depth": "basic",
        "auto_parameters": False,
        "include_answer": False,
        "include_raw_content": False,
        "include_usage": True,
        "max_results": 5,
    }
    assert response.query == "things to do in Kyoto"
    assert response.results[0].url == RESULT["url"]
    assert (response.credits, response.request_id, response.skipped) == (1, "r-1", 0)
    assert response.retrieved_at == NOW


def test_null_title_does_not_lose_the_result() -> None:
    search, _ = search_with(replying(json={"results": [{**RESULT, "title": None}]}))

    assert search.search("kyoto").results[0].title == ""


def test_empty_results_are_not_an_error() -> None:
    search, _ = search_with(replying(json={"results": []}))

    response = search.search("kyoto")

    assert response.results == []
    assert response.credits is None


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "text",
        {"title": "no url", "content": "x"},
        {"url": "https://example.com", "title": "no content"},
        {**RESULT, "url": ""},
        {**RESULT, "content": None},
    ],
)
def test_bad_result_is_skipped_and_counted(bad: Any) -> None:
    search, _ = search_with(replying(json={"results": [bad, RESULT]}))

    response = search.search("kyoto")

    assert len(response.results) == 1
    assert response.skipped == 1


@pytest.mark.parametrize(
    "reply",
    [
        {"content": b"<html>not json</html>"},
        {"content": b"\xff\xfe"},
        {"json": []},
        {"json": {}},
        {"json": {"results": "none"}},
        {"json": {"results": [{"nothing": "useful"}]}},
    ],
)
def test_malformed_response(reply: dict[str, Any]) -> None:
    assert failure(replying(**reply)).kind is SearchErrorKind.MALFORMED_RESPONSE


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (400, "bad_request"),
        (401, "auth"),
        (403, "auth"),
        (422, "bad_request"),
        (429, "rate_limited"),
        (432, "quota_exhausted"),
        (433, "quota_exhausted"),
        (434, "server_error"),
        (500, "server_error"),
        (204, "server_error"),
    ],
)
def test_error_statuses(status: int, kind: str) -> None:
    error = failure(replying(status, content=f"echo {KEY}".encode()))

    assert error.kind == kind
    assert error.status_code == status


def test_redirects_are_not_followed_even_if_the_client_would() -> None:
    reply = replying(302, headers={"Location": "https://elsewhere.example.com/"})

    error = failure(reply, follow_redirects=True)

    assert error.status_code == 302


@pytest.mark.parametrize(
    ("header", "expected"),
    [("12", 12.0), ("soon", None), ("-1", None), ("inf", None)],
)
def test_retry_after(header: str, expected: float | None) -> None:
    error = failure(replying(429, headers={"retry-after": header}))

    assert error.retry_after == expected


@pytest.mark.parametrize(
    ("raised", "kind"),
    [
        (httpx.ReadTimeout, SearchErrorKind.TIMEOUT),
        (httpx.ConnectTimeout, SearchErrorKind.TIMEOUT),
        (httpx.ConnectError, SearchErrorKind.NETWORK),
        (httpx.RemoteProtocolError, SearchErrorKind.NETWORK),
    ],
)
def test_transport_failures(
    raised: type[httpx.TransportError], kind: SearchErrorKind
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise raised("boom", request=request)

    assert failure(handler).kind is kind


@pytest.mark.parametrize("query", ["", "   ", "x" * 401])
def test_invalid_query_sends_nothing(query: str) -> None:
    search, requests = search_with(replying(json={"results": []}))

    with pytest.raises(ValueError, match="query"):
        search.search(query)

    assert requests == []


@pytest.mark.parametrize("max_results", [0, 21])
def test_invalid_max_results(max_results: int) -> None:
    with pytest.raises(ValueError, match="max_results"):
        TavilySearch(SecretStr(KEY), max_results=max_results)


def test_default_path_uses_one_httpx_post(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        calls.append(kwargs)
        return httpx.Response(200, json={"results": []})

    monkeypatch.setattr(httpx, "post", fake_post)

    TavilySearch(SecretStr(KEY)).search("kyoto")

    (call,) = calls
    assert call["timeout"] == 20.0
    assert call["follow_redirects"] is False
    assert KEY not in repr(call)
