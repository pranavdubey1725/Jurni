"""Schemas for the Research Agent.

Three groups, kept separate on purpose:

* Domain models: what Python builds and the report contains.
* ``Candidate``: internal, between extraction and ranking.
* ``*Draft`` / ``*Output``: the shape requested from the LLM. They check shape
  only, so Python can drop one bad item without losing the whole response.

A ``quote_traced`` claim means its quote was found in a retrieved passage. It
does not mean the claim is true.
"""

import re
import unicodedata
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from enum import StrEnum
from itertools import combinations
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    field_validator,
    model_validator,
)

from jurni.schemas.matching import (
    alias_is_linked,
    linked_aliases,
    mentions,
    same_attraction,
)

MAX_ATTRACTIONS = 5


def _text(min_length: int, max_length: int) -> StringConstraints:
    return StringConstraints(
        strip_whitespace=True, min_length=min_length, max_length=max_length
    )


Name = Annotated[str, _text(2, 100)]
Text = Annotated[str, _text(1, 600)]
ShortText = Annotated[str, _text(1, 300)]
Quote = Annotated[str, _text(15, 500)]
Currency = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
SourceId = Annotated[str, StringConstraints(pattern=r"^S[1-9]\d*$")]
PassageId = Annotated[str, StringConstraints(pattern=r"^S[1-9]\d*-P[1-9]\d*$")]
CandidateId = Annotated[str, StringConstraints(pattern=r"^C[1-9]\d*$")]
Minutes = Annotated[int, Field(ge=15, le=1440)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Request -----------------------------------------------------------------


class Budget(Model):
    """Per person. Carried for the planner; research never filters on it."""

    amount: Decimal = Field(gt=0)
    currency: Currency


class ResearchRequest(Model):
    destination: Name
    trip_days: int = Field(ge=1, le=30)
    interests: list[Name] = Field(default_factory=list, max_length=5)
    preferences: list[Name] = Field(default_factory=list, max_length=10)
    constraints: list[Name] = Field(default_factory=list, max_length=10)
    budget: Budget | None = None
    start_date: date | None = None

    @field_validator("interests", "preferences", "constraints")
    @classmethod
    def no_duplicates(cls, values: list[str]) -> list[str]:
        if len({value.casefold() for value in values}) != len(values):
            raise ValueError("duplicate entries")
        return values


# --- Sources and evidence ----------------------------------------------------


class Passage(Model):
    id: PassageId
    text: str = Field(min_length=1, max_length=2000)


class Source(Model):
    id: SourceId
    url: HttpUrl
    title: str = Field(max_length=300)
    retrieved_at: AwareDatetime
    passages: list[Passage] = Field(min_length=1)

    @model_validator(mode="after")
    def passages_belong_to_source(self) -> Self:
        if any(not p.id.startswith(f"{self.id}-P") for p in self.passages):
            raise ValueError("passage id does not match source id")
        return self


class Claim(Model):
    text: Text
    passage_id: PassageId
    quote: Quote
    support: Literal["quote_traced"] = "quote_traced"


def _normalise_quote(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def quote_in_passage(quote: str, passage: str) -> bool:
    """Exact match, ignoring only differences in whitespace."""
    return _normalise_quote(quote) in _normalise_quote(passage)


class SourcedDuration(Model):
    min_minutes: Minutes
    max_minutes: Minutes
    claim: Claim

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.min_minutes > self.max_minutes:
            raise ValueError("min_minutes exceeds max_minutes")
        return self


# --- Entry fees and opening hours --------------------------------------------


class InfoStatus(StrEnum):
    """There is deliberately no "verified" status."""

    SOURCED = "sourced"
    UNVERIFIED = "unverified"
    UNAVAILABLE = "unavailable"
    CONFLICTING = "conflicting"


class FeeAudience(StrEnum):
    ADULT = "adult"
    CHILD = "child"
    OTHER = "other"
    UNSPECIFIED = "unspecified"


# A crude English check; it rejects "feel free to visit" and "not free".
_FREE_WORDING = re.compile(
    r"(?<!not )(?<!\bno )(?:"
    r"\bfree (?:entry|admission|of charge)\b"
    r"|(?<!feel )\bfree to (?:enter|visit)\b"
    r"|\b(?:entry|admission|entrance)(?: fee)?(?: is|:)? free\b"
    r"|\bno (?:entry|admission|entrance) (?:fee|charge)\b"
    r")"
    r"(?! (?:is )?(?:not|unavailable)\b)",
    re.IGNORECASE,
)
# Free for one group only, so it cannot describe adults or everyone.
_LIMITED_TO_GROUP = re.compile(
    r"\b(?:for|to) (?:children|kids|students|members|residents|seniors)\b"
    r"|\bunder[- ]\d+",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


class FeeReading(Model):
    is_free: bool
    amount: Decimal | None
    currency: Currency | None
    applies_to: FeeAudience
    claim: Claim

    @model_validator(mode="after")
    def supported_by_quote(self) -> Self:
        quote = _normalise_quote(self.claim.quote)
        if self.is_free:
            if self.amount is not None or self.currency is not None:
                raise ValueError("a free entry has no amount or currency")
            if not _FREE_WORDING.search(quote):
                raise ValueError("quote does not state that entry is free")
            general = (FeeAudience.ADULT, FeeAudience.UNSPECIFIED)
            if self.applies_to in general and _LIMITED_TO_GROUP.search(quote):
                raise ValueError("quote says entry is free only for some visitors")
        else:
            if self.amount is None or self.amount <= 0:
                raise ValueError("a paid entry needs an amount above zero")
            numbers = {Decimal(n.replace(",", "")) for n in _NUMBER.findall(quote)}
            if self.amount not in numbers:
                raise ValueError("amount is not written in the quote")
        return self


def fees_conflict(readings: Sequence[FeeReading]) -> bool:
    """Whether readings for the same audience disagree."""
    return any(
        a.applies_to == b.applies_to
        and (
            a.is_free != b.is_free
            or a.amount != b.amount
            # An unstated currency does not contradict a stated one.
            or (a.currency and b.currency and a.currency != b.currency)
        )
        for a, b in combinations(readings, 2)
    )


def _check_status(status: InfoStatus, count: int, note: str | None) -> None:
    if status in (InfoStatus.UNAVAILABLE, InfoStatus.UNVERIFIED) and count:
        raise ValueError(f"status '{status}' cannot carry a value")
    if status is InfoStatus.SOURCED and not count:
        raise ValueError("status 'sourced' needs a claim")
    if status is InfoStatus.CONFLICTING and count < 2:
        raise ValueError("status 'conflicting' needs at least two claims")
    if status in (InfoStatus.UNVERIFIED, InfoStatus.CONFLICTING) and not note:
        raise ValueError(f"status '{status}' needs a note")


class EntryFee(Model):
    status: InfoStatus
    readings: list[FeeReading] = Field(default_factory=list, max_length=3)
    note: ShortText | None = None

    @model_validator(mode="after")
    def status_matches_readings(self) -> Self:
        _check_status(self.status, len(self.readings), self.note)
        if self.readings:
            conflicting = self.status is InfoStatus.CONFLICTING
            if fees_conflict(self.readings) != conflicting:
                raise ValueError("status does not match whether fees disagree")
        return self


class OpeningHours(Model):
    """Claims only; schedules are not interpreted in this version."""

    status: InfoStatus
    claims: list[Claim] = Field(default_factory=list, max_length=3)
    note: ShortText | None = None

    @model_validator(mode="after")
    def status_matches_claims(self) -> Self:
        _check_status(self.status, len(self.claims), self.note)
        return self


# --- Attraction --------------------------------------------------------------


class SourcedInfo(Model):
    """Everything here is backed by claims."""

    facts: list[Claim] = Field(min_length=1, max_length=5)
    location: Claim | None = None
    visit_duration: SourcedDuration | None = None
    entry_fee: EntryFee
    opening_hours: OpeningHours

    def claims(self) -> list[Claim]:
        claims = [*self.facts, *self.opening_hours.claims]
        claims += [reading.claim for reading in self.entry_fee.readings]
        if self.location:
            claims.append(self.location)
        if self.visit_duration:
            claims.append(self.visit_duration.claim)
        return claims


class Verdict(StrEnum):
    MET = "met"
    VIOLATED = "violated"
    UNKNOWN = "unknown"


class ConstraintCheck(Model):
    constraint_index: int = Field(ge=0)
    verdict: Verdict
    reasoning: ShortText
    claim: Claim | None = None

    @model_validator(mode="after")
    def evidence_matches_verdict(self) -> Self:
        if (self.verdict is Verdict.UNKNOWN) != (self.claim is None):
            raise ValueError("'met' and 'violated' need a claim; 'unknown' has none")
        return self


class DurationEstimate(Model):
    min_minutes: Minutes
    max_minutes: Minutes

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.min_minutes > self.max_minutes:
            raise ValueError("min_minutes exceeds max_minutes")
        return self


class GeneratedContent(Model):
    """Model-written summaries and judgements. None of this is verified fact."""

    description: Text
    suitability_score: int = Field(ge=1, le=10)
    suitability_reasoning: Text
    constraint_checks: list[ConstraintCheck]
    duration_estimate: DurationEstimate | None = None


class Attraction(Model):
    rank: int = Field(ge=1, le=MAX_ATTRACTIONS)
    name: Name
    aliases: list[Name] = Field(default_factory=list, max_length=3)
    sourced: SourcedInfo
    generated: GeneratedContent
    unverified: list[ShortText] = Field(default_factory=list)


class Exclusion(Model):
    """A candidate ruled out by a constraint, with the evidence."""

    name: Name
    constraint_index: int = Field(ge=0)
    claim: Claim


# --- Report ------------------------------------------------------------------


def ranking_key(
    attraction: Attraction, sources: Sequence[Source]
) -> tuple[int, int, int, int, str]:
    """Sort key for ranking; smaller sorts first.

    Fewest unknown constraints, then highest score, most distinct source
    domains, most traced claims and name.
    """
    claims = {(c.passage_id, c.quote) for c in attraction.sourced.claims()}
    passage_ids = {passage_id for passage_id, _ in claims}
    domains = {
        (source.url.host or "").removeprefix("www.")
        for source in sources
        if any(p.id in passage_ids for p in source.passages)
    }
    unknown = sum(
        check.verdict is Verdict.UNKNOWN
        for check in attraction.generated.constraint_checks
    )
    return (
        unknown,
        -attraction.generated.suitability_score,
        -len(domains),
        -len(claims),
        attraction.name.casefold(),
    )


class StopReason(StrEnum):
    SUFFICIENT = "sufficient"
    SINGLE_ROUND = "single_round"
    LIMIT_REACHED = "limit_reached"
    NO_NEW_EVIDENCE = "no_new_evidence"
    NO_VALID_QUERIES = "no_valid_queries"
    QUOTA_EXHAUSTED = "quota_exhausted"
    STEP_FAILED = "step_failed"


class ResearchReport(Model):
    request: ResearchRequest
    attractions: list[Attraction] = Field(max_length=MAX_ATTRACTIONS)
    excluded: list[Exclusion] = Field(default_factory=list)
    sources: list[Source]
    gaps: list[Text] = Field(default_factory=list)
    stop_reason: StopReason
    generated_at: AwareDatetime

    @model_validator(mode="after")
    def consistent(self) -> Self:
        passages = self._passages()
        self._check_claims(passages)
        self._check_constraints()
        self._check_names(passages)
        self._check_ranking()
        if len(self.attractions) < MAX_ATTRACTIONS and not self.gaps:
            raise ValueError("fewer than 5 attractions needs a gap explaining why")
        return self

    def _passages(self) -> dict[str, str]:
        everything = [p for source in self.sources for p in source.passages]
        for label, values in (
            ("source id", [s.id for s in self.sources]),
            ("source url", [str(s.url) for s in self.sources]),
            ("passage id", [p.id for p in everything]),
        ):
            if len(set(values)) != len(values):
                raise ValueError(f"duplicate {label}")
        return {p.id: p.text for p in everything}

    def _check_claims(self, passages: dict[str, str]) -> None:
        claims = [exclusion.claim for exclusion in self.excluded]
        for attraction in self.attractions:
            claims += attraction.sourced.claims()
            claims += [
                check.claim
                for check in attraction.generated.constraint_checks
                if check.claim
            ]
        for claim in claims:
            if claim.passage_id not in passages:
                raise ValueError(f"unknown passage {claim.passage_id}")
            if not quote_in_passage(claim.quote, passages[claim.passage_id]):
                raise ValueError(f"quote not found in {claim.passage_id}")

    def _check_constraints(self) -> None:
        expected = list(range(len(self.request.constraints)))
        for attraction in self.attractions:
            checks = attraction.generated.constraint_checks
            if sorted(c.constraint_index for c in checks) != expected:
                raise ValueError("each constraint needs exactly one check")
            if any(c.verdict is Verdict.VIOLATED for c in checks):
                raise ValueError("an attraction with a violation must be excluded")
        if any(e.constraint_index not in expected for e in self.excluded):
            raise ValueError("exclusion refers to an unknown constraint")

    def _check_names(self, passages: dict[str, str]) -> None:
        for attraction in self.attractions:
            for alias in attraction.aliases:
                if not any(
                    alias_is_linked(attraction.name, alias, text)
                    for text in passages.values()
                ):
                    raise ValueError(f"alias '{alias}' is not linked by any passage")

            names = (attraction.name, *attraction.aliases)
            naming = {
                passage_id
                for passage_id, text in passages.items()
                if any(mentions(text, name) for name in names)
            }
            cited = {c.passage_id for c in attraction.sourced.claims()}
            if not cited & naming:
                raise ValueError(f"no cited passage names '{attraction.name}'")
            # Constraint evidence must be about this attraction, so a passage
            # naming only bracketed text (often a district) does not count.
            strong = linked_aliases(
                attraction.name,
                attraction.aliases,
                list(passages.values()),
                explicit_only=True,
            )
            about = cited | {
                passage_id
                for passage_id, text in passages.items()
                if any(mentions(text, name) for name in (attraction.name, *strong))
            }
            for check in attraction.generated.constraint_checks:
                claim = check.claim
                if claim and claim.passage_id not in about:
                    raise ValueError("constraint evidence is about another place")

        for a, b in combinations(self.attractions, 2):
            texts = list(passages.values())
            if same_attraction(a.name, a.aliases, b.name, b.aliases, texts):
                raise ValueError(f"'{a.name}' and '{b.name}' are the same attraction")

    def _check_ranking(self) -> None:
        ranks = [a.rank for a in self.attractions]
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError("ranks must be 1..n in order")
        keys = [ranking_key(a, self.sources) for a in self.attractions]
        if keys != sorted(keys):
            raise ValueError("attractions are not in ranking order")


# --- Internal ----------------------------------------------------------------


class Candidate(Model):
    """Checked and merged extraction, before evaluation and ranking."""

    id: CandidateId
    name: Name
    aliases: list[Name] = Field(default_factory=list)
    facts: list[Claim] = Field(min_length=1)
    location: Claim | None = None
    visit_duration: SourcedDuration | None = None
    fee_readings: list[FeeReading] = Field(default_factory=list)
    hours_claims: list[Claim] = Field(default_factory=list)
    # True when something was reported but its quote could not be traced.
    untraced_fee: bool = False
    untraced_hours: bool = False


# --- LLM output shapes -------------------------------------------------------
# Strict structured output needs every field present, so there are no defaults:
# optional values are sent as null.


class ClaimDraft(Model):
    text: str
    passage_id: str
    quote: str


class DurationDraft(Model):
    min_minutes: int
    max_minutes: int
    claim: ClaimDraft


class FeeDraft(Model):
    is_free: bool
    amount: str | None
    currency: str | None
    applies_to: FeeAudience
    claim: ClaimDraft


class ExtractedAttraction(Model):
    name: str
    aliases: list[str]
    facts: list[ClaimDraft]
    location: ClaimDraft | None
    visit_duration: DurationDraft | None
    fee_readings: list[FeeDraft]
    hours: list[ClaimDraft]


class ExtractionOutput(Model):
    attractions: list[ExtractedAttraction]


class ConstraintCheckDraft(Model):
    constraint_index: int
    verdict: Verdict
    reasoning: str
    claim: ClaimDraft | None


class DurationEstimateDraft(Model):
    min_minutes: int
    max_minutes: int


class Evaluation(Model):
    candidate_id: str
    description: str
    suitability_score: int
    suitability_reasoning: str
    constraint_checks: list[ConstraintCheckDraft]
    duration_estimate: DurationEstimateDraft | None
    opening_hours_disagree: bool


class EvaluationOutput(Model):
    evaluations: list[Evaluation]
