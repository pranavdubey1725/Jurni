"""One real Groq structured-output request. Runs only with --run-integration."""

import groq
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from jurni.core.config import GROQ_MODEL, load_settings

pytestmark = pytest.mark.integration

PASSAGE_ID = "S1-P1"
PASSAGE = "The Example Garden opens daily from 9 am and is known for autumn colour."


class Claim(BaseModel):
    # Strict mode needs every field required and no extra properties.
    model_config = ConfigDict(extra="forbid")

    text: str
    passage_id: str
    quote: str


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[Claim]


def test_structured_output() -> None:
    settings = load_settings()
    client = groq.Groq(
        api_key=settings.groq_api_key.get_secret_value(),
        base_url="https://api.groq.com",  # ignore any GROQ_BASE_URL override
        max_retries=0,  # exactly one request
        timeout=30,
    )

    failure = None
    try:
        raw = client.chat.completions.with_raw_response.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Extract factual claims from the passage. Each "
                    "quote must be copied exactly from the passage.",
                },
                {"role": "user", "content": f"[{PASSAGE_ID}] {PASSAGE}"},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "extraction",
                    "strict": True,
                    "schema": Extraction.model_json_schema(),
                },
            },
            reasoning_effort="low",
            include_reasoning=False,
            max_completion_tokens=2048,
        )
        completion = raw.parse()
    except groq.APIStatusError as error:
        failure = f"Groq returned HTTP {error.status_code}: {error.message}"
    except groq.APIError as error:
        failure = f"Groq request failed: {type(error).__name__}"
    # Fail outside the except block so no SDK traceback is attached.
    if failure:
        pytest.fail(failure, pytrace=False)

    choice = completion.choices[0]
    print(f"\nmodel: {completion.model}  finish_reason: {choice.finish_reason}")
    print(f"response: {completion.model_dump_json()}")
    print(f"usage: {completion.usage}")
    for name, value in sorted(raw.headers.items()):
        if name.startswith("x-ratelimit-"):
            print(f"{name}: {value}")

    assert choice.finish_reason == "stop"
    try:
        extraction = Extraction.model_validate_json(choice.message.content or "")
    except ValidationError as error:
        pytest.fail(f"Output did not match the schema:\n{error}", pytrace=False)
    for claim in extraction.claims:
        print(
            f"- {claim.text} [{claim.passage_id}] quote_found={claim.quote in PASSAGE}"
        )
    assert extraction.claims
    assert all(claim.passage_id == PASSAGE_ID for claim in extraction.claims)
