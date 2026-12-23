"""Turn search results into ``Source`` and ``Passage`` objects.

Passage text is kept as Tavily sent it (Markdown, line breaks and cut-off words
included), apart from trimming the ends, so that quotes can be traced exactly.
"""

import re
import unicodedata

from pydantic import BaseModel, ConfigDict, HttpUrl, TypeAdapter, ValidationError

from jurni.schemas.research import Passage, Source
from jurni.tools.web_search import SearchResponse

MAX_PASSAGE_LENGTH = 2000  # the limit in the Passage schema
MAX_TITLE_LENGTH = 300

# Tavily joins the excerpts of one page with this marker.
_EXCERPT_MARKER = re.compile("\\[(?:\\.\\.\\.|\u2026)\\]")
# Where to cut an over-long excerpt, best first.
_BREAKS = ("\n\n", "\n", ". ", " ")
_URL = TypeAdapter(HttpUrl)


class AddResult(BaseModel):
    """What one search response added to the registry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    new_passage_ids: list[str]
    skipped: list[str]  # why results were not used


def _split_long(text: str) -> list[str]:
    pieces = []
    while len(text) > MAX_PASSAGE_LENGTH:
        window = text[:MAX_PASSAGE_LENGTH]
        cut = MAX_PASSAGE_LENGTH
        for separator in _BREAKS:
            position = window.rfind(separator)
            if position > 0:
                cut = position + len(separator)
                break
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    pieces.append(text)
    return pieces


def split_passages(content: str) -> list[str]:
    """Split a result's content into passage texts. Nothing but space is lost."""
    return [
        piece
        for excerpt in _EXCERPT_MARKER.split(content)
        for piece in _split_long(excerpt.strip())
        if piece
    ]


def _same_text(text: str) -> str:
    """Two passages are repeats if quote tracing could not tell them apart."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def _parse_url(url: str) -> HttpUrl | None:
    try:
        parsed = _URL.validate_python(url)
    except ValidationError:
        return None
    if parsed.username or parsed.password or "." not in (parsed.host or ""):
        return None
    return parsed


class SourceRegistry:
    """The sources of one research run.

    IDs are assigned in order of first appearance and never change. They are
    stable within a run, not between runs.
    """

    def __init__(self) -> None:
        self._sources: dict[str, Source] = {}  # keyed by URL without fragment

    @property
    def sources(self) -> list[Source]:
        """A copy of the sources, in ID order."""
        return [source.model_copy(deep=True) for source in self._sources.values()]

    def add(self, response: SearchResponse) -> AddResult:
        """Add a search response, keeping only passages not already held."""
        new_ids: list[str] = []
        skipped: list[str] = []
        for number, result in enumerate(response.results, start=1):
            url = _parse_url(result.url)
            if url is None:
                skipped.append(f"result {number}: unsupported URL")
                continue
            texts = split_passages(result.content)
            if not texts:
                skipped.append(f"result {number}: no text")
                continue

            key = str(url).split("#", 1)[0]
            existing = self._sources.get(key)
            source_id = existing.id if existing else f"S{len(self._sources) + 1}"
            passages = list(existing.passages) if existing else []
            held = {_same_text(passage.text) for passage in passages}
            for text in texts:
                if _same_text(text) in held:
                    continue
                held.add(_same_text(text))
                passage = Passage(id=f"{source_id}-P{len(passages) + 1}", text=text)
                passages.append(passage)
                new_ids.append(passage.id)

            # A URL seen again keeps its first title, address and timestamp.
            self._sources[key] = Source(
                id=source_id,
                url=existing.url if existing else url,
                title=existing.title
                if existing
                else result.title.strip()[:MAX_TITLE_LENGTH],
                retrieved_at=existing.retrieved_at
                if existing
                else response.retrieved_at,
                passages=passages,
            )
        return AddResult(new_passage_ids=new_ids, skipped=skipped)
