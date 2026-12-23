"""Tavily web search: one call makes exactly one request, with no retries.

Result text comes from arbitrary web pages. Treat it as untrusted data.
"""

import math
from collections.abc import Callable, Generator
from datetime import UTC, datetime
from enum import StrEnum

import httpx
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
)

SEARCH_URL = "https://api.tavily.com/search"
MAX_QUERY_LENGTH = 400  # our own limit


class SearchErrorKind(StrEnum):
    AUTH = "auth"
    RATE_LIMITED = "rate_limited"
    QUOTA_EXHAUSTED = "quota_exhausted"
    BAD_REQUEST = "bad_request"
    SERVER_ERROR = "server_error"  # also any other unexpected status
    TIMEOUT = "timeout"
    NETWORK = "network"
    MALFORMED_RESPONSE = "malformed_response"


_STATUS_KINDS = {
    400: SearchErrorKind.BAD_REQUEST,
    401: SearchErrorKind.AUTH,
    403: SearchErrorKind.AUTH,
    422: SearchErrorKind.BAD_REQUEST,
    429: SearchErrorKind.RATE_LIMITED,
    432: SearchErrorKind.QUOTA_EXHAUSTED,
    433: SearchErrorKind.QUOTA_EXHAUSTED,
}


class SearchError(Exception):
    """A failed search. Never carries the key, headers or response body."""

    def __init__(
        self,
        kind: SearchErrorKind,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        status = f" (HTTP {status_code})" if status_code else ""
        super().__init__(f"Tavily search failed: {kind}{status}")
        self.kind = kind
        self.status_code = status_code
        self.retry_after = retry_after


class SearchResult(BaseModel):
    # Tavily sends more fields than we use.
    model_config = ConfigDict(extra="ignore", frozen=True)

    title: str = ""
    url: str = Field(min_length=1)
    content: str
    score: float | None = None

    @field_validator("title", mode="before")
    @classmethod
    def missing_title_is_blank(cls, value: object) -> object:
        return "" if value is None else value


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str
    results: list[SearchResult]
    skipped: int = 0  # results that were malformed
    retrieved_at: AwareDatetime
    credits: float | None = None
    request_id: str | None = None


class _BearerAuth(httpx.Auth):
    """Adds the key at send time, so it never appears in printed arguments."""

    def __init__(self, key: SecretStr) -> None:
        self._key = key

    def auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response]:
        request.headers["Authorization"] = f"Bearer {self._key.get_secret_value()}"
        yield request


def _utc_now() -> datetime:
    return datetime.now(UTC)


class TavilySearch:
    """Basic-depth Tavily search (1 credit per call).

    Args:
        api_key: Tavily key.
        max_results: Results to ask for, 1 to 20.
        timeout: Seconds allowed for each network step, not the whole request.
        client: HTTP client to use. The caller owns and closes it.
        clock: Returns the retrieval time, with a timezone.
    """

    def __init__(
        self,
        api_key: SecretStr,
        *,
        max_results: int = 5,
        timeout: float = 20.0,
        client: httpx.Client | None = None,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        if not 1 <= max_results <= 20:
            raise ValueError("max_results must be between 1 and 20")
        self._auth = _BearerAuth(api_key)
        self._max_results = max_results
        self._timeout = timeout
        self._client = client
        self._clock = clock

    def search(self, query: str) -> SearchResponse:
        """Run one search.

        Raises:
            ValueError: The query is blank or too long. Nothing is sent.
            SearchError: The request failed or the response was unusable.
        """
        query = query.strip()
        if not 1 <= len(query) <= MAX_QUERY_LENGTH:
            raise ValueError(f"query must be 1 to {MAX_QUERY_LENGTH} characters")
        return self._parse(query, self._send(query))

    def _send(self, query: str) -> httpx.Response:
        post = self._client.post if self._client else httpx.post
        failure = None
        try:
            response = post(
                SEARCH_URL,
                json={
                    "query": query,
                    "search_depth": "basic",
                    "auto_parameters": False,  # could otherwise cost 2 credits
                    "include_answer": False,
                    "include_raw_content": False,
                    "include_usage": True,
                    "max_results": self._max_results,
                },
                auth=self._auth,
                timeout=self._timeout,
                follow_redirects=False,
            )
        except httpx.TimeoutException:
            failure = SearchErrorKind.TIMEOUT
        except httpx.HTTPError:
            failure = SearchErrorKind.NETWORK
        # Raised outside the except block, so no request details are chained.
        if failure:
            raise SearchError(failure)

        if response.status_code != 200:
            kind = _STATUS_KINDS.get(response.status_code, SearchErrorKind.SERVER_ERROR)
            raise SearchError(kind, response.status_code, _retry_after(response))
        return response

    def _parse(self, query: str, response: httpx.Response) -> SearchResponse:
        try:
            body = response.json()
        except ValueError:
            body = None
        items = body.get("results") if isinstance(body, dict) else None
        if not isinstance(items, list):
            raise SearchError(SearchErrorKind.MALFORMED_RESPONSE, 200)

        results = []
        for item in items:
            try:
                results.append(SearchResult.model_validate(item))
            except ValidationError:
                continue
        if items and not results:
            raise SearchError(SearchErrorKind.MALFORMED_RESPONSE, 200)

        usage = body.get("usage")
        credits = usage.get("credits") if isinstance(usage, dict) else None
        request_id = body.get("request_id")
        return SearchResponse(
            query=query,
            results=results,
            skipped=len(items) - len(results),
            retrieved_at=self._clock(),
            credits=credits if isinstance(credits, int | float) else None,
            request_id=request_id if isinstance(request_id, str) else None,
        )


def _retry_after(response: httpx.Response) -> float | None:
    try:
        seconds = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None
