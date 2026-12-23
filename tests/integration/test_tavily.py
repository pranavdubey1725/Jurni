"""One real Tavily basic search (1 credit). Runs only with --run-integration."""

import pytest

from jurni.agents.research.passages import SourceRegistry
from jurni.core.config import load_settings
from jurni.tools.web_search import SearchError, TavilySearch

pytestmark = pytest.mark.integration


def test_basic_search() -> None:
    settings = load_settings()
    search = TavilySearch(settings.tavily_api_key, max_results=3)

    failure = None
    try:
        response = search.search("top things to do in Kyoto")
    except SearchError as error:
        failure = str(error)
    if failure:
        pytest.fail(failure, pytrace=False)

    registry = SourceRegistry()
    added = registry.add(response)
    print(f"\nresponse: {response.model_dump_json()}")
    print(f"passages: {added.new_passage_ids}  skipped: {added.skipped}")

    assert registry.sources
