"""Offline tests for merging candidates. All data is made up."""

from typing import Any

from jurni.agents.research.merging import merge_candidates
from jurni.schemas.research import Candidate, Claim


def claim(passage_id: str, quote: str = "a quote long enough") -> Claim:
    return Claim(text="A fact.", passage_id=passage_id, quote=quote)


def candidate(name: str, passage_id: str = "S1-P1", **fields: Any) -> Candidate:
    return Candidate(id="C1", name=name, facts=[claim(passage_id)], **fields)


def names(candidates: list[Candidate]) -> list[tuple[str, str]]:
    return [(c.id, c.name) for c in candidates]


def test_ids_follow_first_appearance_and_never_change() -> None:
    first = merge_candidates([], [candidate("Alpha Garden")], [])
    second = merge_candidates(
        first, [candidate("Beta Temple"), candidate("alpha-garden")], []
    )

    assert names(second) == [("C1", "Alpha Garden"), ("C2", "Beta Temple")]


def test_merging_joins_evidence_without_repeats() -> None:
    merged = merge_candidates(
        [candidate("Alpha Garden", untraced_hours=True)],
        [candidate("Alpha Garden"), candidate("Alpha Garden", "S2-P1")],
        [],
    )

    (only,) = merged
    assert [c.passage_id for c in only.facts] == ["S1-P1", "S2-P1"]
    assert only.untraced_hours


def test_explicit_alias_merges_and_is_recorded() -> None:
    texts = ["Kinkaku-ji, also known as the Golden Pavilion, shines."]

    merged = merge_candidates(
        [candidate("Kinkaku-ji", aliases=["Golden Pavilion"])],
        [candidate("Golden Pavilion")],
        texts,
    )

    (only,) = merged
    assert (only.name, only.aliases) == ("Kinkaku-ji", ["Golden Pavilion"])


def test_bracketed_alias_and_look_alikes_stay_separate() -> None:
    texts = ["Example Garden (Arashiyama) is calm."]

    merged = merge_candidates(
        [candidate("Example Garden", aliases=["Arashiyama"])],
        [
            candidate("Arashiyama"),
            candidate("Kinkaku-ji"),
            candidate("Ginkaku-ji"),
        ],
        texts,
    )

    assert [c.name for c in merged] == [
        "Example Garden",
        "Arashiyama",
        "Kinkaku-ji",
        "Ginkaku-ji",
    ]
