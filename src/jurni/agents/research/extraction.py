"""Extract checked candidates from passages.

The model proposes; Python accepts each item only if its evidence holds up.
"""

import json
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, ConfigDict, ValidationError

from jurni.agents.research.merging import claim_key, merge_candidates, unique
from jurni.agents.research.prompts import EXTRACTION_SYSTEM, extraction_message
from jurni.core.llm import LLMClient, LLMError, LLMErrorKind
from jurni.core.pacing import PacingStop, StopKind
from jurni.schemas.matching import compact, linked_aliases, mentions, same_name
from jurni.schemas.research import (
    Candidate,
    Claim,
    ClaimDraft,
    DurationDraft,
    ExtractedAttraction,
    ExtractionOutput,
    FeeDraft,
    FeeReading,
    Passage,
    ResearchRequest,
    Source,
    SourcedDuration,
    quote_in_passage,
)

MAX_BATCH_CHARS = 5000  # passage text per request
MAX_OUTPUT_TOKENS = 2500
MAX_BATCHES_PER_SEARCH = 2
MAX_CALLS_PER_RUN = 8
_LINK_SIGNS = ("http://", "https://", "www.", "](")


class Unprocessed(BaseModel):
    """Passages that produced nothing, and why."""

    model_config = ConfigDict(frozen=True)

    passage_ids: list[str]
    reason: str


class ExtractionReport(BaseModel):
    """What one search's passages led to."""

    model_config = ConfigDict(frozen=True)

    calls: int
    dropped: list[str]
    unprocessed: list[Unprocessed]


def make_batches(passages: Sequence[Passage]) -> list[list[Passage]]:
    """Group passages in order, keeping one source together when it fits."""
    by_source: dict[str, list[Passage]] = {}
    for passage in passages:
        by_source.setdefault(passage.id.split("-")[0], []).append(passage)

    batches: list[list[Passage]] = []
    batch: list[Passage] = []
    size = 0
    for group in by_source.values():
        group_size = sum(len(p.text) for p in group)
        if batch and size + group_size > MAX_BATCH_CHARS >= group_size:
            batches.append(batch)
            batch, size = [], 0
        for passage in group:
            if batch and size + len(passage.text) > MAX_BATCH_CHARS:
                batches.append(batch)
                batch, size = [], 0
            batch.append(passage)
            size += len(passage.text)
    if batch:
        batches.append(batch)
    return batches


def _has_link(text: str) -> bool:
    return any(sign in text.casefold() for sign in _LINK_SIGNS)


class _Checker:
    """Checks one attraction's items against the passages that were sent."""

    def __init__(
        self,
        names: Sequence[str],
        other_names: Sequence[str],
        texts: dict[str, str],
        dropped: list[str],
    ) -> None:
        self._names = names
        self._others = other_names
        self._texts = texts
        self._dropped = dropped

    def _names_this(self, text: str) -> bool:
        return any(mentions(text, name) for name in self._names)

    def _names_another(self, text: str) -> bool:
        return any(mentions(text, name) for name in self._others)

    def _problem(self, claim: Claim) -> str | None:
        passage = self._texts.get(claim.passage_id)
        if passage is None:
            return "passage was not sent"
        if not quote_in_passage(claim.quote, passage):
            return "quote not found"
        if _has_link(claim.text):
            return "text contains a link"
        if not self._names_this(passage):
            return "passage does not name the attraction"
        # Where a passage names several places, the quote must settle which.
        if self._names_another(passage) and (
            not self._names_this(claim.quote) or self._names_another(claim.quote)
        ):
            return "ambiguous: the passage names other places"
        return None

    def reject(self, label: str, reason: str) -> None:
        self._dropped.append(f"{self._names[0]}: {label}: {reason}")

    def claim(self, draft: ClaimDraft, label: str) -> Claim | None:
        try:
            claim = Claim.model_validate(draft.model_dump())
        except ValidationError:
            self.reject(label, "invalid length or passage id")
            return None
        problem = self._problem(claim)
        if problem:
            self.reject(label, problem)
            return None
        return claim

    def claims(self, drafts: Sequence[ClaimDraft], label: str) -> list[Claim]:
        checked = (self.claim(draft, label) for draft in drafts)
        return unique((c for c in checked if c), claim_key)

    def fee(self, draft: FeeDraft) -> FeeReading | None:
        claim = self.claim(draft.claim, "entry fee")
        if claim is None:
            return None
        amount = None
        if draft.amount is not None:
            try:
                amount = Decimal(draft.amount.replace(",", "").strip())
            except InvalidOperation:
                self.reject("entry fee", "amount is not a number")
                return None
        currency = (draft.currency or "").strip().upper()
        if not (len(currency) == 3 and currency.isascii() and currency.isalpha()):
            currency = ""  # unusable, so treated as unstated
        try:
            return FeeReading(
                is_free=draft.is_free,
                amount=amount,
                currency=currency or None,
                applies_to=draft.applies_to,
                claim=claim,
            )
        except ValidationError:
            self.reject("entry fee", "value not supported by the quote")
            return None

    def duration(self, draft: DurationDraft) -> SourcedDuration | None:
        claim = self.claim(draft.claim, "visit duration")
        if claim is None:
            return None
        try:
            return SourcedDuration(
                min_minutes=draft.min_minutes,
                max_minutes=draft.max_minutes,
                claim=claim,
            )
        except ValidationError:
            self.reject("visit duration", "impossible range")
            return None


def _check_attraction(
    item: ExtractedAttraction,
    other_names: Sequence[str],
    texts: dict[str, str],
    dropped: list[str],
) -> Candidate | None:
    name = item.name.strip()
    if not 2 <= len(name) <= 100 or _has_link(name):
        dropped.append("attraction: unusable name")
        return None

    passages = list(texts.values())
    proposed = [
        alias
        for alias in unique((a.strip() for a in item.aliases), compact)
        if 2 <= len(alias) <= 100
        and compact(alias) != compact(name)
        and not _has_link(alias)
    ]
    aliases = linked_aliases(name, proposed, passages)[:3]
    for alias in proposed:
        if alias not in aliases:
            dropped.append(f"{name}: alias '{alias}': not linked by a passage")
    # Bracketed text is too often a district to serve as evidence on its own.
    strong = linked_aliases(name, aliases, passages, explicit_only=True)

    names = (name, *strong)
    others = [
        other
        for other in other_names
        if not any(same_name(other, own) for own in (name, *aliases))
    ]
    check = _Checker(names, others, texts, dropped)

    facts = check.claims(item.facts, "fact")
    if not facts:
        dropped.append(f"{name}: no supported fact")
        return None
    fees = [(draft, check.fee(draft)) for draft in item.fee_readings]
    hours = [(draft, check.claim(draft, "opening hours")) for draft in item.hours]
    return Candidate(
        id="C1",  # replaced when merged
        name=name,
        aliases=aliases,
        facts=facts,
        location=check.claim(item.location, "location") if item.location else None,
        visit_duration=check.duration(item.visit_duration)
        if item.visit_duration
        else None,
        fee_readings=[reading for _, reading in fees if reading],
        hours_claims=unique((claim for _, claim in hours if claim), claim_key),
        untraced_fee=any(reading is None for _, reading in fees),
        untraced_hours=any(claim is None for _, claim in hours),
    )


def parse_reply(content: str, dropped: list[str]) -> list[ExtractedAttraction] | None:
    """The well-formed attractions, or ``None`` if the reply is unusable."""
    try:
        items = json.loads(content)["attractions"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return None
    if not isinstance(items, list):
        return None
    attractions = []
    for number, item in enumerate(items, start=1):
        try:
            attractions.append(ExtractedAttraction.model_validate(item))
        except ValidationError:
            dropped.append(f"attraction {number}: wrong shape")
    return attractions


class Extractor:
    """Extraction for one run. ``candidates`` accumulates across searches.

    Args:
        llm: Use a ``PacedLLM`` so requests are paced.
        request: What is being researched.
    """

    def __init__(self, llm: LLMClient, request: ResearchRequest) -> None:
        self._llm = llm
        self._request = request
        self._texts: dict[str, str] = {}
        self.candidates: list[Candidate] = []
        self.calls = 0
        self.stopped: str | None = None  # set once no more requests may be made

    def extract(
        self, sources: Sequence[Source], passage_ids: Sequence[str]
    ) -> ExtractionReport:
        """Process one search's new passages. Never repeats a request."""
        wanted = set(passage_ids)
        passages = [p for s in sources for p in s.passages if p.id in wanted]
        calls_before = self.calls
        dropped: list[str] = []
        unprocessed: list[Unprocessed] = []

        for number, batch in enumerate(make_batches(passages), start=1):
            reason = self.stopped
            if not reason and number > MAX_BATCHES_PER_SEARCH:
                reason = "batch limit for one search"
            if not reason and self.calls >= MAX_CALLS_PER_RUN:
                reason = "call limit for the run"
            if not reason:
                reason = self._process(batch, dropped)
            if reason:
                ids = [p.id for p in batch]
                unprocessed.append(Unprocessed(passage_ids=ids, reason=reason))

        return ExtractionReport(
            calls=self.calls - calls_before,
            dropped=dropped,
            unprocessed=unprocessed,
        )

    def _process(self, batch: list[Passage], dropped: list[str]) -> str | None:
        """Send one batch. Returns why it produced nothing, if it did."""
        message = extraction_message(self._request, batch)
        try:
            response = self._llm.complete(
                EXTRACTION_SYSTEM, message, ExtractionOutput, MAX_OUTPUT_TOKENS
            )
        except PacingStop as stop:
            if stop.kind is not StopKind.REQUEST_TOO_LARGE:
                self.stopped = str(stop)
            return str(stop)
        except LLMError as error:
            self.calls += 1
            if error.kind in (LLMErrorKind.RATE_LIMITED, LLMErrorKind.AUTH):
                self.stopped = str(error)
            return str(error)
        self.calls += 1

        if response.finish_reason != "stop":
            return f"reply incomplete ({response.finish_reason or 'no reason given'})"
        items = parse_reply(response.content, dropped)
        if items is None:
            return "reply was not usable JSON"
        self._accept(batch, items, dropped)
        return None

    def _place_names(
        self, items: list[ExtractedAttraction], passages: list[str]
    ) -> list[str]:
        """Every place a shared passage might be talking about."""
        entries = [(c.name, c.aliases) for c in self.candidates]
        entries += [(i.name.strip(), i.aliases) for i in items]
        names: list[str] = []
        for name, aliases in entries:
            explicit = linked_aliases(name, aliases, passages, explicit_only=True)
            names += [name, *explicit]
        destination = self._request.destination
        # A one-letter "name" would make every passage look ambiguous.
        return [
            n
            for n in unique(names, compact)
            if len(compact(n)) >= 2 and not same_name(n, destination)
        ]

    def _accept(
        self,
        batch: list[Passage],
        items: list[ExtractedAttraction],
        dropped: list[str],
    ) -> None:
        texts = {p.id: p.text for p in batch}
        self._texts.update(texts)
        destination = self._request.destination
        items = [i for i in items if not same_name(i.name, destination)]
        others = self._place_names(items, list(texts.values()))
        checked = (_check_attraction(i, others, texts, dropped) for i in items)
        self.candidates = merge_candidates(
            self.candidates,
            [c for c in checked if c],
            list(self._texts.values()),
        )
