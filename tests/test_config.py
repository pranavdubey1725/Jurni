"""Offline tests for configuration loading. All keys here are fake."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from jurni.core.config import ConfigError, Settings, load_settings

FAKE_ENV = {"GROQ_API_KEY": "fake-groq", "TAVILY_API_KEY": "fake-tavily"}


def values(settings: Settings) -> tuple[str, str]:
    return (
        settings.groq_api_key.get_secret_value(),
        settings.tavily_api_key.get_secret_value(),
    )


def write_env(tmp_path: Path, text: str, encoding: str = "utf-8") -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding=encoding)
    return path


def test_loads_from_environment() -> None:
    settings = load_settings(FAKE_ENV, env_file=None)

    assert values(settings) == ("fake-groq", "fake-tavily")


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_loads_from_env_file(tmp_path: Path, encoding: str) -> None:
    path = write_env(
        tmp_path,
        "GROQ_API_KEY=file-groq\nTAVILY_API_KEY='file-tavily'\n",
        encoding,
    )

    assert values(load_settings({}, path)) == ("file-groq", "file-tavily")


def test_environment_overrides_file_but_blank_does_not(tmp_path: Path) -> None:
    path = write_env(tmp_path, "GROQ_API_KEY=file-groq\nTAVILY_API_KEY=file-tavily\n")
    environ = {"GROQ_API_KEY": "env-groq", "TAVILY_API_KEY": "  "}

    assert values(load_settings(environ, path)) == ("env-groq", "file-tavily")


def test_surrounding_whitespace_is_stripped() -> None:
    environ = {"GROQ_API_KEY": " fake-groq\r\n", "TAVILY_API_KEY": "\tfake-tavily "}

    assert values(load_settings(environ, None)) == ("fake-groq", "fake-tavily")


def test_dollar_signs_are_not_interpolated(tmp_path: Path) -> None:
    path = write_env(tmp_path, "GROQ_API_KEY=a${HOME}b\nTAVILY_API_KEY=t\n")

    assert values(load_settings({}, path))[0] == "a${HOME}b"


@pytest.mark.parametrize("missing", ["GROQ_API_KEY", "TAVILY_API_KEY"])
@pytest.mark.parametrize("blank", [None, "", "   "])
def test_missing_or_blank_key_is_named(missing: str, blank: str | None) -> None:
    environ = dict(FAKE_ENV)
    if blank is None:
        del environ[missing]
    else:
        environ[missing] = blank

    with pytest.raises(ConfigError, match=f"{missing} is missing or blank"):
        load_settings(environ, None)


def test_all_problems_are_reported_together(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as error:
        load_settings({}, tmp_path / "does-not-exist")

    assert "GROQ_API_KEY" in str(error.value)
    assert "TAVILY_API_KEY" in str(error.value)


def test_name_without_value_counts_as_missing(tmp_path: Path) -> None:
    path = write_env(tmp_path, "GROQ_API_KEY\nTAVILY_API_KEY=\n")

    with pytest.raises(ConfigError, match="GROQ_API_KEY is missing"):
        load_settings({}, path)


@pytest.mark.parametrize("bad", ["sec ret", "sec\nret", "sec\u00e9ret"])
def test_unusable_characters_are_rejected_without_echoing(bad: str) -> None:
    with pytest.raises(ConfigError) as error:
        load_settings({**FAKE_ENV, "GROQ_API_KEY": bad}, None)

    assert "GROQ_API_KEY" in str(error.value)
    assert "sec" not in str(error.value)


def test_keys_are_masked_and_settings_are_frozen() -> None:
    settings = load_settings(FAKE_ENV, None)

    for text in (repr(settings), str(settings), settings.model_dump_json()):
        assert "fake-groq" not in text
        assert "fake-tavily" not in text
    with pytest.raises(ValidationError):
        settings.groq_api_key = settings.tavily_api_key
