"""One real Tavily basic search (1 credit). Runs only with --run-integration."""

from collections.abc import Generator

import httpx
import pytest
from pydantic import BaseModel, SecretStr, ValidationError

from jurni.core.config import load_settings

pytestmark = pytest.mark.integration

SEARCH_URL = "https://api.tavily.com/search"


class BearerAuth(httpx.Auth):
    """Adds the key at send time, so it never appears in printed arguments."""

    def __init__(self, key: SecretStr) -> None:
        self._key = key

    def auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response]:
        request.headers["Authorization"] = f"Bearer {self._key.get_secret_value()}"
        yield request


class Result(BaseModel):
    title: str
    url: str
    content: str
    score: float


class SearchResponse(BaseModel):
    results: list[Result]
    usage: dict[str, int | float] | None = None
    request_id: str | None = None


def test_basic_search() -> None:
    settings = load_settings()
    payload = {
        "query": "top things to do in Kyoto",
        "search_depth": "basic",
        "auto_parameters": False,  # could otherwise upgrade to 2 credits
        "include_answer": False,
        "include_raw_content": False,
        "include_usage": True,
        "max_results": 3,
    }

    # One request: httpx does not retry, and redirects are not followed.
    response = httpx.post(
        SEARCH_URL,
        json=payload,
        auth=BearerAuth(settings.tavily_api_key),
        timeout=30,
    )
    if response.status_code != 200:
        pytest.fail(f"Tavily returned HTTP {response.status_code}", pytrace=False)

    try:
        parsed = SearchResponse.model_validate_json(response.content)
    except ValidationError as error:
        pytest.fail(f"Unexpected Tavily response shape:\n{error}", pytrace=False)

    print(f"\nresponse: {response.text}")
    print(f"\ntop-level fields: {sorted(response.json())}")
    print(f"usage: {parsed.usage}")
    for result in parsed.results:
        print(
            f"- {result.url}\n  score={result.score} "
            f"content_chars={len(result.content)} "
            f"chunk_separators={result.content.count('[...]')}"
        )

    assert parsed.results
    assert all(r.url.startswith(("http://", "https://")) for r in parsed.results)
