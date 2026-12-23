"""Offline tests for source construction and passage splitting."""

from datetime import UTC, datetime, timedelta

import pytest

from jurni.agents.research.passages import (
    MAX_PASSAGE_LENGTH,
    SourceRegistry,
    split_passages,
)
from jurni.schemas.research import ResearchReport, quote_in_passage
from jurni.tools.web_search import SearchResponse, SearchResult

NOW = datetime(2026, 12, 23, 10, 0, tzinfo=UTC)


def result(url: str, content: str, title: str = "Example") -> SearchResult:
    return SearchResult(url=url, content=content, title=title)


def response(*results: SearchResult, when: datetime = NOW) -> SearchResponse:
    return SearchResponse(query="q", results=list(results), retrieved_at=when)


def passage_ids(registry: SourceRegistry) -> list[str]:
    return [p.id for source in registry.sources for p in source.passages]


# --- Splitting ---------------------------------------------------------------


def test_splits_on_the_excerpt_marker() -> None:
    content = "First one. [...] Second one.\n\n[\u2026]\nThird one."

    assert split_passages(content) == ["First one.", "Second one.", "Third one."]


@pytest.mark.parametrize("content", ["", "  \n\t ", "[...]", " [...]  [...] "])
def test_empty_content_gives_no_passages(content: str) -> None:
    assert split_passages(content) == []


def test_markdown_line_breaks_and_truncation_are_preserved() -> None:
    text = "## Gion\n\nSee **the** [shrine](https://x.example.com)  and never bloc"

    assert split_passages(f"  {text}\n") == [text]


@pytest.mark.parametrize(
    ("separator", "ending"),
    [("\n\n", "a"), ("\n", "a"), (". ", "."), (" ", "a")],
)
def test_long_text_is_split_at_a_natural_break(separator: str, ending: str) -> None:
    text = "a" * 1500 + separator + "b" * 1500

    first, second = split_passages(text)

    assert first.endswith(ending)
    assert second == "b" * 1500


def test_long_text_without_breaks_loses_nothing() -> None:
    text = "x" * (2 * MAX_PASSAGE_LENGTH + 1)

    pieces = split_passages(text)

    assert [len(p) for p in pieces] == [2000, 2000, 1]
    assert "".join(pieces) == text


# --- Sources -----------------------------------------------------------------


def test_ids_follow_first_appearance() -> None:
    registry = SourceRegistry()

    added = registry.add(
        response(
            result("https://example.com/b", "One. [...] Two."),
            result("https://example.com/a", "Three."),
        )
    )

    assert added.new_passage_ids == ["S1-P1", "S1-P2", "S2-P1"]
    assert added.skipped == []
    assert [s.id for s in registry.sources] == ["S1", "S2"]
    assert str(registry.sources[0].url) == "https://example.com/b"
    assert registry.sources[0].retrieved_at == NOW


def test_repeated_url_keeps_its_id_and_adds_only_new_passages() -> None:
    registry = SourceRegistry()
    registry.add(response(result("https://example.com/a#top", "One.", "First")))
    registry.add(response(result("https://example.com/b", "Other.")))

    added = registry.add(
        response(
            result("https://EXAMPLE.com/a#other", "One. [...] New text.", "Second"),
            result("https://example.com/a", "New   text. [...] More."),
            when=NOW + timedelta(hours=1),
        )
    )

    assert added.new_passage_ids == ["S1-P2", "S1-P3"]
    first = registry.sources[0]
    assert [p.text for p in first.passages] == ["One.", "New text.", "More."]
    assert (first.title, first.retrieved_at) == ("First", NOW)
    assert str(first.url) == "https://example.com/a#top"
    assert len(passage_ids(registry)) == len(set(passage_ids(registry)))


def test_adding_the_same_response_twice_changes_nothing() -> None:
    registry = SourceRegistry()
    search = response(result("https://example.com/a", "One. [...] One. [...] Two."))

    assert registry.add(search).new_passage_ids == ["S1-P1", "S1-P2"]
    before = registry.sources
    assert registry.add(search).new_passage_ids == []
    assert registry.sources == before


def test_urls_that_may_differ_are_not_merged() -> None:
    urls = [
        "https://example.com/a",
        "https://example.com/a/",
        "https://example.com/a?page=2",
        "https://www.example.com/a",
        "http://example.com/a",
    ]
    registry = SourceRegistry()

    registry.add(response(*(result(url, "Text.") for url in urls)))

    assert [s.id for s in registry.sources] == ["S1", "S2", "S3", "S4", "S5"]


@pytest.mark.parametrize(
    "url",
    [
        "not a url",
        "ftp://example.com/a",
        "javascript:alert(1)",
        "http://localhost/a",
        "https://user:secret@example.com/a",
        "https://user@example.com/a",
    ],
)
def test_unsupported_url_is_skipped_without_using_an_id(url: str) -> None:
    registry = SourceRegistry()

    added = registry.add(
        response(result(url, "Text."), result("https://example.com", "Text."))
    )

    assert added.skipped == ["result 1: unsupported URL"]
    assert added.new_passage_ids == ["S1-P1"]


def test_result_without_text_is_skipped() -> None:
    registry = SourceRegistry()

    added = registry.add(response(result("https://example.com/a", " [...] ")))

    assert added.skipped == ["result 1: no text"]
    assert registry.sources == []


def test_long_title_is_cut() -> None:
    registry = SourceRegistry()

    registry.add(response(result("https://example.com", "Text.", "t" * 400)))

    assert registry.sources[0].title == "t" * 300


def test_returned_sources_cannot_change_the_registry() -> None:
    registry = SourceRegistry()
    registry.add(response(result("https://example.com", "Text.")))

    registry.sources[0].passages.clear()

    assert passage_ids(registry) == ["S1-P1"]


# --- Compatibility with the Stage 3 schemas ----------------------------------

CONTENT = (
    "## Example Garden\n\n**Example Garden** opens daily\nfrom 9 am. [...] "
    "Adult admission is 600 yen."
)


def test_quotes_trace_to_one_passage_only() -> None:
    registry = SourceRegistry()
    registry.add(response(result("https://example.com", CONTENT)))
    first, second = registry.sources[0].passages

    assert quote_in_passage("opens daily from 9 am", first.text)
    assert quote_in_passage("Adult admission is 600 yen", second.text)
    spanning = "from 9 am. Adult admission"
    assert not any(quote_in_passage(spanning, p.text) for p in (first, second))


def test_built_sources_form_a_valid_report() -> None:
    registry = SourceRegistry()
    registry.add(response(result("https://example.com", CONTENT)))
    fact = {
        "text": "It opens daily.",
        "passage_id": "S1-P1",
        "quote": "opens daily from 9 am",
    }

    ResearchReport.model_validate(
        {
            "request": {"destination": "Kyoto", "trip_days": 1},
            "attractions": [
                {
                    "rank": 1,
                    "name": "Example Garden",
                    "sourced": {
                        "facts": [fact],
                        "entry_fee": {"status": "unavailable"},
                        "opening_hours": {"status": "unavailable"},
                    },
                    "generated": {
                        "description": "A garden.",
                        "suitability_score": 5,
                        "suitability_reasoning": "A reason.",
                        "constraint_checks": [],
                    },
                }
            ],
            "sources": registry.sources,
            "gaps": ["Only one attraction."],
            "stop_reason": "single_round",
            "generated_at": NOW,
        }
    )
