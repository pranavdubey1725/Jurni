"""Offline tests for the research schemas and name matching. All data is made up."""

from copy import deepcopy
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from jurni.schemas.matching import (
    alias_is_linked,
    linked_aliases,
    mentions,
    same_attraction,
    same_name,
)
from jurni.schemas.research import (
    Attraction,
    Claim,
    ConstraintCheck,
    EntryFee,
    EvaluationOutput,
    ExtractionOutput,
    FeeReading,
    OpeningHours,
    ResearchReport,
    ResearchRequest,
    Source,
)

WHEN = "2026-12-23T10:00:00+05:30"


def claim(passage_id: str, quote: str, text: str = "A fact.") -> dict[str, Any]:
    return {"text": text, "passage_id": passage_id, "quote": quote}


def source(number: int, url: str, text: str) -> dict[str, Any]:
    return {
        "id": f"S{number}",
        "url": url,
        "title": "Example",
        "retrieved_at": WHEN,
        "passages": [{"id": f"S{number}-P1", "text": text}],
    }


def fee(passage_id: str, quote: str, amount: str) -> dict[str, Any]:
    return {
        "is_free": False,
        "amount": amount,
        "currency": "JPY",
        "applies_to": "adult",
        "claim": claim(passage_id, quote),
    }


UNAVAILABLE_FEE = {"status": "unavailable", "readings": []}
UNAVAILABLE_HOURS = {"status": "unavailable", "claims": []}
UNKNOWN_CHECK = {
    "constraint_index": 0,
    "verdict": "unknown",
    "reasoning": "Stairs are not mentioned.",
    "claim": None,
}


def garden() -> dict[str, Any]:
    return {
        "rank": 1,
        "name": "Example Garden",
        "sourced": {
            "facts": [claim("S2-P1", "praise Example Garden for its autumn colour")],
            "location": claim("S1-P1", "in the northern hills"),
            "entry_fee": {
                "status": "conflicting",
                "note": "Sources give different adult fees.",
                "readings": [
                    fee("S1-P1", "Adult admission is 600 yen", "600"),
                    fee("S2-P1", "Adult tickets cost 800 yen", "800"),
                ],
            },
            "opening_hours": {
                "status": "sourced",
                "claims": [claim("S1-P1", "opens daily from 9 am to 5 pm")],
            },
        },
        "generated": {
            "description": "A hillside garden.",
            "suitability_score": 8,
            "suitability_reasoning": "Matches the interest in gardens.",
            "constraint_checks": [dict(UNKNOWN_CHECK)],
        },
    }


def temple() -> dict[str, Any]:
    return {
        "rank": 2,
        "name": "Example Temple",
        "sourced": {
            "facts": [claim("S3-P1", "Example Temple has a quiet moss courtyard")],
            "entry_fee": dict(UNAVAILABLE_FEE),
            "opening_hours": dict(UNAVAILABLE_HOURS),
        },
        "generated": {
            "description": "A calm courtyard.",
            "suitability_score": 7,
            "suitability_reasoning": "Matches the interest in temples.",
            "constraint_checks": [dict(UNKNOWN_CHECK)],
        },
    }


def report() -> dict[str, Any]:
    return {
        "request": {
            "destination": "Kyoto",
            "trip_days": 3,
            "constraints": ["no long stair climbs"],
            "budget": {"amount": "15000", "currency": "JPY"},
        },
        "attractions": [garden(), temple()],
        "excluded": [
            {
                "name": "Example Tower",
                "constraint_index": 0,
                "claim": claim("S4-P1", "reached only by a climb of 400 stairs"),
            }
        ],
        "sources": [
            source(
                1,
                "https://example.com/garden",
                "Example Garden, in the northern hills, opens daily from 9 am to "
                "5 pm. Adult admission is 600 yen.",
            ),
            source(
                2,
                "https://example.org/guide",
                "Visitors praise Example Garden for its autumn colour. Adult "
                "tickets cost 800 yen.",
            ),
            source(
                3,
                "https://example.net/temple",
                "Example Temple has a quiet moss courtyard that many visitors "
                "spend about an hour in.",
            ),
            source(
                4,
                "https://example.net/tower",
                "Example Tower is reached only by a climb of 400 stairs.",
            ),
        ],
        "gaps": ["Only 2 eligible attractions were found."],
        "stop_reason": "single_round",
        "generated_at": WHEN,
    }


def assert_invalid(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ResearchReport.model_validate(data)


def ranked(*attractions: dict[str, Any]) -> list[dict[str, Any]]:
    return [{**a, "rank": n} for n, a in enumerate(attractions, start=1)]


# --- Request -----------------------------------------------------------------


def test_minimal_request() -> None:
    request = ResearchRequest(destination=" Kyoto ", trip_days=1)

    assert request.destination == "Kyoto"
    assert request.budget is None


@pytest.mark.parametrize(
    "changes",
    [
        {"trip_days": 0},
        {"trip_days": 31},
        {"destination": "K"},
        {"interests": ["Food", "food"]},
        {"interests": [f"interest {n}" for n in range(6)]},
        {"budget": {"amount": "100", "currency": "yen"}},
        {"budget": {"amount": "0", "currency": "JPY"}},
        {"query": "plan me a trip"},
    ],
)
def test_invalid_request(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ResearchRequest.model_validate(
            {"destination": "Kyoto", "trip_days": 2, **changes}
        )


# --- Sources, claims, fees and hours -----------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"url": "not a url"},
        {"retrieved_at": "2026-12-23T10:00:00"},
        {"passages": []},
        {"passages": [{"id": "S2-P1", "text": "Wrong source."}]},
    ],
)
def test_invalid_source(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Source.model_validate({**source(1, "https://example.com", "Text."), **changes})


def test_claim_cannot_be_marked_verified() -> None:
    with pytest.raises(ValidationError):
        Claim.model_validate(
            {**claim("S1-P1", "a quote long enough"), "support": "verified"}
        )


@pytest.mark.parametrize(
    "quote",
    [
        "Entry is free for everyone",
        "Free admission on all days",
        "The garden is free to enter",
        "There is no entrance fee here",
    ],
)
def test_free_needs_free_entry_wording(quote: str) -> None:
    FeeReading.model_validate(
        {
            "is_free": True,
            "amount": None,
            "currency": None,
            "applies_to": "adult",
            "claim": claim("S1-P1", quote),
        }
    )


@pytest.mark.parametrize(
    "quote",
    [
        "Feel free to visit the garden",
        "The garden is not free to enter",
        "A free shuttle bus runs daily",
        "No fee information is listed",
        "There is no free entry here",
        "Free entry is not available",
        "Free admission for children under 6",
    ],
)
def test_misleading_free_wording_is_rejected(quote: str) -> None:
    with pytest.raises(ValidationError, match="free"):
        FeeReading.model_validate(
            {
                "is_free": True,
                "amount": None,
                "currency": None,
                "applies_to": "adult",
                "claim": claim("S1-P1", quote),
            }
        )


def test_child_only_free_entry_is_allowed_for_children() -> None:
    FeeReading.model_validate(
        {
            "is_free": True,
            "amount": None,
            "currency": None,
            "applies_to": "child",
            "claim": claim("S1-P1", "Free admission for children under 6"),
        }
    )


def test_amount_may_use_thousands_separator() -> None:
    FeeReading.model_validate(fee("S1-P1", "Tickets are 1,200 yen each", "1200"))


@pytest.mark.parametrize(
    "changes",
    [
        {"amount": "60"},
        {"amount": None},
        {"amount": "-600"},
        {"is_free": True},
    ],
)
def test_invalid_fee_reading(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        FeeReading.model_validate(
            {**fee("S1-P1", "Adult admission is 600 yen", "600"), **changes}
        )


ADULT_600 = fee("S1-P1", "Adult admission is 600 yen", "600")
ADULT_800 = fee("S2-P1", "Adult tickets cost 800 yen", "800")
CHILD_300 = {
    **fee("S1-P1", "Child admission is 300 yen", "300"),
    "applies_to": "child",
}


@pytest.mark.parametrize(
    "data",
    [
        {"status": "unavailable"},
        {"status": "unverified", "note": "Could not be traced."},
        {"status": "sourced", "readings": [ADULT_600]},
        {"status": "sourced", "readings": [ADULT_600, CHILD_300]},
        {"status": "sourced", "readings": [ADULT_600, {**ADULT_600, "currency": None}]},
        {"status": "conflicting", "readings": [ADULT_600, ADULT_800], "note": "n"},
    ],
)
def test_consistent_entry_fee(data: dict[str, Any]) -> None:
    EntryFee.model_validate(data)


@pytest.mark.parametrize(
    "data",
    [
        {"status": "unavailable", "readings": [ADULT_600]},
        {"status": "unverified"},
        {"status": "unverified", "readings": [ADULT_600], "note": "n"},
        {"status": "sourced"},
        {"status": "sourced", "readings": [ADULT_600, ADULT_800]},
        {"status": "conflicting", "readings": [ADULT_600], "note": "n"},
        {"status": "conflicting", "readings": [ADULT_600, CHILD_300], "note": "n"},
        {"status": "conflicting", "readings": [ADULT_600, ADULT_800]},
        {"status": "verified", "readings": [ADULT_600]},
    ],
)
def test_inconsistent_entry_fee(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EntryFee.model_validate(data)


HOURS = claim("S1-P1", "opens daily from 9 am to 5 pm")


@pytest.mark.parametrize(
    ("data", "valid"),
    [
        ({"status": "unavailable"}, True),
        ({"status": "unverified", "note": "Could not be traced."}, True),
        ({"status": "sourced", "claims": [HOURS]}, True),
        ({"status": "conflicting", "claims": [HOURS, HOURS], "note": "n"}, True),
        ({"status": "unavailable", "claims": [HOURS]}, False),
        ({"status": "unverified"}, False),
        ({"status": "sourced"}, False),
        ({"status": "conflicting", "claims": [HOURS], "note": "n"}, False),
        ({"status": "conflicting", "claims": [HOURS, HOURS]}, False),
    ],
)
def test_opening_hours_status(data: dict[str, Any], valid: bool) -> None:
    if valid:
        OpeningHours.model_validate(data)
    else:
        with pytest.raises(ValidationError):
            OpeningHours.model_validate(data)


@pytest.mark.parametrize("verdict", ["met", "violated"])
def test_met_and_violated_need_evidence(verdict: str) -> None:
    base = {**UNKNOWN_CHECK, "verdict": verdict}

    with pytest.raises(ValidationError, match="need a claim"):
        ConstraintCheck.model_validate(base)
    ConstraintCheck.model_validate(
        {**base, "claim": claim("S1-P1", "a quote long enough")}
    )


def test_unknown_has_no_evidence() -> None:
    with pytest.raises(ValidationError, match="'unknown' has none"):
        ConstraintCheck.model_validate(
            {**UNKNOWN_CHECK, "claim": claim("S1-P1", "a quote long enough")}
        )


# --- Report ------------------------------------------------------------------


def test_example_report_is_valid_and_round_trips() -> None:
    parsed = ResearchReport.model_validate(report())

    assert ResearchReport.model_validate_json(parsed.model_dump_json()) == parsed
    assert parsed.attractions[0].sourced.facts[0].support == "quote_traced"


def test_report_may_have_no_attractions() -> None:
    ResearchReport.model_validate({**report(), "attractions": []})


def test_over_budget_fee_stays_eligible() -> None:
    data = report()
    data["request"]["budget"] = {"amount": "1", "currency": "JPY"}

    assert len(ResearchReport.model_validate(data).attractions) == 2


def test_quote_may_differ_only_in_whitespace() -> None:
    data = report()
    passage = data["sources"][2]["passages"][0]
    passage["text"] = passage["text"].replace("quiet moss", "quiet\n  moss")

    ResearchReport.model_validate(data)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"quote": "entry is completely free"}, "quote not found"),
        ({"passage_id": "S9-P1"}, "unknown passage"),
    ],
)
def test_untraceable_claim(changes: dict[str, str], message: str) -> None:
    data = report()
    data["attractions"][0]["sourced"]["facts"][0].update(changes)

    assert_invalid(data, message)


def test_exclusion_claim_is_traced_and_required() -> None:
    data = report()
    data["excluded"][0]["claim"]["quote"] = "there are no stairs at all"
    assert_invalid(data, "quote not found")

    del data["excluded"][0]["claim"]
    assert_invalid(data, "claim")


def test_exclusion_needs_a_real_constraint() -> None:
    data = report()
    data["excluded"][0]["constraint_index"] = 1

    assert_invalid(data, "unknown constraint")


@pytest.mark.parametrize(
    "checks",
    [[], [UNKNOWN_CHECK, UNKNOWN_CHECK], [{**UNKNOWN_CHECK, "constraint_index": 1}]],
)
def test_each_constraint_checked_once(checks: list[dict[str, Any]]) -> None:
    data = report()
    data["attractions"][0]["generated"]["constraint_checks"] = checks

    assert_invalid(data, "exactly one check")


def test_violating_attraction_cannot_be_listed() -> None:
    data = report()
    data["attractions"][0]["generated"]["constraint_checks"] = [
        {
            **UNKNOWN_CHECK,
            "verdict": "violated",
            "claim": claim("S1-P1", "in the northern hills"),
        }
    ]

    assert_invalid(data, "must be excluded")


def test_constraint_evidence_must_be_about_the_attraction() -> None:
    data = report()
    data["attractions"][0]["generated"]["constraint_checks"] = [
        {
            **UNKNOWN_CHECK,
            "verdict": "met",
            "claim": claim("S3-P1", "has a quiet moss courtyard"),
        }
    ]

    assert_invalid(data, "about another place")


def test_name_must_appear_in_a_cited_passage() -> None:
    data = report()
    data["attractions"][1]["name"] = "Imaginary Palace"

    assert_invalid(data, "no cited passage names")


def test_alias_must_be_linked_by_a_passage() -> None:
    data = report()
    data["attractions"][1]["aliases"] = ["Moss Temple"]
    assert_invalid(data, "not linked")

    passage = data["sources"][2]["passages"][0]
    passage["text"] += " Example Temple, also known as Moss Temple."
    ResearchReport.model_validate(data)


def test_same_attraction_cannot_be_listed_twice() -> None:
    data = report()
    data["attractions"] = ranked(garden(), {**garden(), "name": "The Example-Garden"})

    assert_invalid(data, "same attraction")


@pytest.mark.parametrize(
    ("section", "value"),
    [("sources", "duplicate source id"), ("url", "duplicate source url")],
)
def test_duplicate_sources(section: str, value: str) -> None:
    data = report()
    extra = deepcopy(data["sources"][3])
    if section == "url":
        extra = source(5, extra["url"], "Another passage.")
    data["sources"].append(extra)

    assert_invalid(data, value)


def test_shortfall_needs_a_gap() -> None:
    assert_invalid({**report(), "gaps": []}, "needs a gap")


def test_no_more_than_five_attractions() -> None:
    data = report()
    data["attractions"] = [garden()] * 6

    assert_invalid(data, "at most 5")


def test_ranks_must_be_sequential() -> None:
    data = report()
    data["attractions"][1]["rank"] = 3

    assert_invalid(data, "ranks must be")


# --- Ranking order -----------------------------------------------------------


def swapped_is_rejected(data: dict[str, Any]) -> None:
    """The given order is valid and the reverse is not."""
    ResearchReport.model_validate(data)
    data["attractions"] = ranked(*reversed(data["attractions"]))
    assert_invalid(data, "ranking order")


def test_fewer_unknowns_outranks_a_higher_score() -> None:
    data = report()
    low = temple()
    low["generated"]["suitability_score"] = 1
    low["generated"]["constraint_checks"] = [
        {
            **UNKNOWN_CHECK,
            "verdict": "met",
            "claim": claim("S3-P1", "has a quiet moss courtyard"),
        }
    ]
    high = garden()
    high["generated"]["suitability_score"] = 10
    data["attractions"] = ranked(low, high)

    swapped_is_rejected(data)


def test_higher_score_comes_first() -> None:
    swapped_is_rejected(report())


def test_more_domains_breaks_a_score_tie() -> None:
    data = report()
    data["attractions"][1]["generated"]["suitability_score"] = 8

    swapped_is_rejected(data)


def test_more_claims_breaks_a_domain_tie() -> None:
    data = report()
    first, second = temple(), garden()
    first["sourced"]["facts"].append(claim("S3-P1", "many visitors spend about"))
    second["generated"]["suitability_score"] = 7
    second["sourced"] = {
        "facts": [claim("S2-P1", "praise Example Garden for its autumn colour")],
        "entry_fee": dict(UNAVAILABLE_FEE),
        "opening_hours": dict(UNAVAILABLE_HOURS),
    }
    data["attractions"] = ranked(first, second)

    swapped_is_rejected(data)


def test_name_is_the_final_tie_break() -> None:
    data = report()
    first, second = garden(), temple()
    first["generated"]["suitability_score"] = 7
    first["sourced"] = {
        "facts": [claim("S2-P1", "praise Example Garden for its autumn colour")],
        "entry_fee": dict(UNAVAILABLE_FEE),
        "opening_hours": dict(UNAVAILABLE_HOURS),
    }
    data["attractions"] = ranked(first, second)

    swapped_is_rejected(data)


def test_attraction_needs_a_fact() -> None:
    data = garden()
    data["sourced"]["facts"] = []

    with pytest.raises(ValidationError):
        Attraction.model_validate(data)


# --- Name matching -----------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("T\u014ddai-ji", "Todaiji"),
        ("Kinkaku-ji", "kinkaku ji"),
        ("Philosopher's Path", "Philosophers Path"),
        ("The Example Garden", "Example Garden"),
        ("Arashiyama Bamboo Grove", "Arashiyama Bambo Grove"),
        ("Kiyomizudera", "Kiyomizudeera"),
    ],
)
def test_variants_match(first: str, second: str) -> None:
    assert same_name(first, second)
    assert same_name(second, first)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Kinkaku-ji", "Ginkaku-ji"),
        ("Higashi Honganji", "Nishi Honganji"),
        ("Imperial Palace East Garden", "Imperial Palace West Garden"),
        ("National Museum of Modern Art Kyoto", "National Museum of Modern Art Tokyo"),
        ("Nishiki Market", "Nishijin Market"),
        ("Example Garden", "Example Temple"),
        ("Kyoto Museum", "Kyoto Art Museum"),
        ("Studio Gallery 1", "Studio Gallery 2"),
        ("Nijo Castle", "Nijo Palace"),
        ("Gion", "Gio"),
        ("\u30ac\u30a4\u30c9", "\u30ab\u30a4\u30c8"),
        ("", ""),
    ],
)
def test_different_places_do_not_match(first: str, second: str) -> None:
    assert not same_name(first, second)
    assert not same_name(second, first)


@pytest.mark.parametrize(
    ("text", "name", "found"),
    [
        ("Visit T\u014ddai-ji early.", "Todaiji", True),
        ("The Arashiyama Bambo Grove is busy.", "Arashiyama Bamboo Grove", True),
        ("Ginkaku-ji is quiet.", "Kinkaku-ji", False),
        ("The heart of the city.", "Art", False),
        ("Nara Parking is full.", "Nara Park", False),
        ("Walk to the Imperial West Garden.", "Imperial East Garden", False),
        ("We saw Nijo. Castle tours run daily.", "Nijo Castle", False),
    ],
)
def test_mentions(text: str, name: str, found: bool) -> None:
    assert mentions(text, name) is found


@pytest.mark.parametrize(
    "text",
    [
        "Kinkaku-ji (Golden Pavilion) shines.",
        "The Golden Pavilion (Kinkaku-ji) shines.",
        "Kinkaku-ji, also known as the Golden Pavilion, shines.",
        "Kinkaku-ji (also called the Golden Pavilion) shines.",
        "The Golden Pavilion is commonly known as Kinkakuji.",
    ],
)
def test_explicitly_linked_alias(text: str) -> None:
    assert alias_is_linked("Kinkaku-ji", "Golden Pavilion", text)


@pytest.mark.parametrize(
    "text",
    [
        "See Kinkaku-ji and the Golden Pavilion.",
        "Kinkaku-ji, Golden Pavilion, Ryoan-ji.",
        "We love Kinkaku-ji. Also known as the Golden Pavilion is another.",
        "Kinkaku-ji is near a shop called Golden Pavilion.",
        "Kinkaku-ji (not the Golden Pavilion Hotel) shines.",
        "The pond at Kinkaku-ji called Golden Pavilion is calm.",
        "A hall lies beside Kinkaku-ji known as Golden Pavilion.",
        "Kinkaku-ji is not known as the Golden Pavilion.",
    ],
)
def test_appearing_together_is_not_a_link(text: str) -> None:
    assert not alias_is_linked("Kinkaku-ji", "Golden Pavilion", text)


def test_only_linked_aliases_are_kept() -> None:
    passages = ["Kinkaku-ji (Golden Pavilion) is near Ryoan-ji."]

    aliases = linked_aliases("Kinkaku-ji", ["Golden Pavilion", "Ryoan-ji"], passages)

    assert aliases == ["Golden Pavilion"]


GENUINE_ALIAS = "Kinkaku-ji, also known as the Golden Pavilion, shines."


def test_same_attraction_through_an_explicit_alias() -> None:
    passages = [GENUINE_ALIAS]
    aliases = ["Golden Pavilion"]

    assert same_attraction("Kinkaku-ji", aliases, "Golden Pavilion", [], passages)
    assert not same_attraction("Kinkaku-ji", aliases, "Ginkaku-ji", [], passages)


def test_aliases_are_not_fuzzy_matched() -> None:
    assert not same_attraction(
        "Kinkaku-ji",
        ["Golden Pavilion"],
        "Golden Pavillion",
        [],
        [GENUINE_ALIAS],
    )


@pytest.mark.parametrize(
    ("name", "bracketed", "text"),
    [
        ("Kinkaku-ji", "Golden Pavilion", "Kinkaku-ji (Golden Pavilion) shines."),
        ("Example Garden", "Arashiyama", "Visit Example Garden (Arashiyama) early."),
        ("Example Temple", "Kyoto", "Example Temple (Kyoto) is calm."),
    ],
)
def test_bracketed_text_supports_a_name_but_never_merges(
    name: str, bracketed: str, text: str
) -> None:
    assert alias_is_linked(name, bracketed, text)
    assert not alias_is_linked(name, bracketed, text, explicit_only=True)
    assert not same_attraction(name, [bracketed], bracketed, [], [text])


@pytest.mark.parametrize(
    "text",
    [
        "Kinkaku-ji (also known as the Golden Pavilion) shines.",
        "The Golden Pavilion, officially called Kinkaku-ji, shines.",
    ],
)
def test_explicit_wording_merges_even_inside_brackets(text: str) -> None:
    assert same_attraction(
        "Kinkaku-ji", ["Golden Pavilion"], "Golden Pavilion", [], [text]
    )


def with_bracketed_district() -> dict[str, Any]:
    data = report()
    data["attractions"][1]["aliases"] = ["Arashiyama"]
    data["sources"][2]["passages"][0]["text"] += " Example Temple (Arashiyama)."
    data["sources"].append(
        source(5, "https://example.com/area", "Arashiyama has many steep steps.")
    )
    return data


def test_report_does_not_merge_a_bracketed_district() -> None:
    data = with_bracketed_district()
    district = temple()
    district["name"] = "Arashiyama"
    district["sourced"]["facts"] = [claim("S5-P1", "Arashiyama has many steep steps")]
    district["generated"]["suitability_score"] = 1
    data["attractions"] = ranked(*data["attractions"], district)
    # Both have one domain and one claim, so the score alone orders them.

    assert len(ResearchReport.model_validate(data).attractions) == 3


def test_district_passage_is_not_constraint_evidence() -> None:
    data = with_bracketed_district()
    data["attractions"][1]["generated"]["constraint_checks"] = [
        {
            **UNKNOWN_CHECK,
            "verdict": "met",
            "claim": claim("S5-P1", "Arashiyama has many steep steps"),
        }
    ]

    assert_invalid(data, "about another place")


# --- Longer names ------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Stay at the Kyoto Tower Hotel.", "Kyoto Tower"),
        ("stay at the kyoto tower hotel", "Kyoto Tower"),
        ("Kyoto Tower Sando is a food hall.", "Kyoto Tower"),
        ("The New Kyoto Tower opens soon.", "Kyoto Tower"),
        ("The Museum of Kyoto is central.", "Kyoto"),
        ("The Kyoto Museum of Art is large.", "Kyoto Museum"),
        ("Fushimi Inari Station is small.", "Fushimi Inari"),
        ("Walk to Nijo Castle.", "Nijo"),
        ("See the Example Garden museum.", "Example Garden"),
    ],
)
def test_part_of_a_longer_name_does_not_match(text: str, name: str) -> None:
    assert not mentions(text, name)


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Kyoto Tower offers city views.", "Kyoto Tower"),
        ("Visit Kyoto Tower.", "Kyoto Tower"),
        ("Japan's Kyoto Tower is tall.", "Kyoto Tower"),
        ("Kyoto Tower, Hotel guests agree, is tall.", "Kyoto Tower"),
        ("# Kyoto Tower\nHotel deals nearby", "Kyoto Tower"),
        ("Kyoto Tower Is Popular", "Kyoto Tower"),
        ("Stay at the Kyoto Tower Hotel.", "Kyoto Tower Hotel"),
        ("The Museum of Kyoto is central.", "Museum of Kyoto"),
        ("Kinkaku-ji Temple glows.", "Kinkaku-ji"),
        ("The Arashiyama\nBamboo Grove is busy.", "Arashiyama Bamboo Grove"),
        ("The Kyoto Tower Hotel faces Kyoto Tower.", "Kyoto Tower"),
    ],
)
def test_full_name_matches(text: str, name: str) -> None:
    assert mentions(text, name)


@pytest.mark.parametrize(
    "text",
    [
        "Visit [Kyoto Tower](https://example.com/k) Hotel.",
        "Visit [Kyoto Tower Hotel](https://example.com/k).",
        "Visit [Kyoto Tower](https://example.com/a_(b)) [Hotel](https://x.example.com).",
        'Visit [Kyoto Tower](https://example.com "Kyoto, Tower") Hotel.',
        "Visit **Kyoto Tower** Hotel.",
        "Visit __Kyoto Tower__ Hotel.",
        "Visit _Kyoto Tower_ hotel.",
        "Visit ***Kyoto*** Tower Hotel.",
        "Visit ~~Kyoto Tower~~ Hotel.",
        "**New** [Kyoto Tower](https://example.com/k) opens soon.",
    ],
)
def test_markdown_does_not_hide_a_longer_name(text: str) -> None:
    assert not mentions(text, "Kyoto Tower")


@pytest.mark.parametrize(
    "text",
    [
        "Visit [Kyoto Tower](https://example.com/k).",
        "Visit **Kyoto Tower**, a landmark.",
        "## **Kyoto Tower**\n\nHotel guests like it.",
        "* Kyoto Tower\n* Hotel Example",
        "![Kyoto Tower](https://example.com/i.jpg)",
        "[Kyoto](https://example.com) **Tower** offers views.",
    ],
)
def test_markdown_full_name_matches(text: str) -> None:
    assert mentions(text, "Kyoto Tower")


def test_markdown_alias_links_are_understood() -> None:
    text = "**[Kinkaku-ji](https://example.com/k)**, also known as _Golden Pavilion_."

    assert alias_is_linked("Kinkaku-ji", "Golden Pavilion", text, explicit_only=True)


def test_underscores_inside_a_word_are_kept() -> None:
    assert not mentions("See kyoto_tower_hotel.jpg", "Kyoto Tower")


def test_longer_names_are_not_merged_or_linked() -> None:
    assert not same_attraction("Kyoto Tower", [], "Kyoto Tower Hotel", [], [])
    assert not alias_is_linked(
        "Kyoto Tower", "Station View", "Kyoto Tower Hotel (Station View)."
    )


def test_report_rejects_a_name_found_only_inside_a_longer_one() -> None:
    data = report()
    data["attractions"][1]["name"] = "Example Temple"
    passage = data["sources"][2]["passages"][0]
    passage["text"] = passage["text"].replace("Temple has", "Temple Hotel has")
    data["attractions"][1]["sourced"]["facts"] = [
        claim("S3-P1", "has a quiet moss courtyard")
    ]

    assert_invalid(data, "no cited passage names")


# --- LLM output shapes -------------------------------------------------------


@pytest.mark.parametrize("model", [ExtractionOutput, EvaluationOutput])
def test_llm_schemas_suit_strict_mode(model: type[BaseModel]) -> None:
    schema = model.model_json_schema()
    objects = [schema, *schema.get("$defs", {}).values()]

    for item in (o for o in objects if o.get("type") == "object"):
        assert item["additionalProperties"] is False
        assert set(item["required"]) == set(item["properties"])
