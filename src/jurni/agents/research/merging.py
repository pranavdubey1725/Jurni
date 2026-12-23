"""Combine candidates that are the same place."""

from collections.abc import Callable, Hashable, Iterable, Sequence

from jurni.schemas.matching import compact, linked_aliases, same_attraction
from jurni.schemas.research import Candidate, Claim, FeeReading


def claim_key(claim: Claim) -> tuple[str, str]:
    """Claims with the same passage and quote are repeats."""
    return claim.passage_id, " ".join(claim.quote.split())


def _fee_key(reading: FeeReading) -> Hashable:
    return (
        reading.is_free,
        reading.amount,
        reading.currency,
        reading.applies_to,
        reading.claim.passage_id,
    )


def unique[T](items: Iterable[T], key: Callable[[T], Hashable]) -> list[T]:
    """The items without repeats, in their original order."""
    found: dict[Hashable, T] = {}
    for item in items:
        found.setdefault(key(item), item)
    return list(found.values())


def _combine(kept: Candidate, other: Candidate, texts: Sequence[str]) -> Candidate:
    # Only names a passage links to the kept name may be listed as aliases.
    others = [
        name
        for name in (*kept.aliases, *other.aliases, other.name)
        if compact(name) != compact(kept.name)
    ]
    return Candidate(
        id=kept.id,
        name=kept.name,
        aliases=linked_aliases(kept.name, unique(others, compact), texts),
        facts=unique((*kept.facts, *other.facts), claim_key),
        location=kept.location or other.location,
        visit_duration=kept.visit_duration or other.visit_duration,
        fee_readings=unique((*kept.fee_readings, *other.fee_readings), _fee_key),
        hours_claims=unique((*kept.hours_claims, *other.hours_claims), claim_key),
        untraced_fee=kept.untraced_fee or other.untraced_fee,
        untraced_hours=kept.untraced_hours or other.untraced_hours,
    )


def merge_candidates(
    existing: Sequence[Candidate],
    found: Sequence[Candidate],
    texts: Sequence[str],
) -> list[Candidate]:
    """Add ``found`` to ``existing``, merging entries for the same place.

    Existing IDs never change; new candidates are numbered after them, whatever
    ID they arrive with. ``texts`` are the passages that justify aliases.
    """
    merged = list(existing)
    for candidate in found:
        for index, kept in enumerate(merged):
            if same_attraction(
                kept.name, kept.aliases, candidate.name, candidate.aliases, texts
            ):
                merged[index] = _combine(kept, candidate, texts)
                break
        else:
            number = len(merged) + 1
            merged.append(candidate.model_copy(update={"id": f"C{number}"}))
    return merged
