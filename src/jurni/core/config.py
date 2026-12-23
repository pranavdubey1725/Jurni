"""Configuration for Jurni: API keys and fixed model choice."""

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr

# Fixed on purpose: there is no runtime or automatic model/provider switching.
GROQ_MODEL = "openai/gpt-oss-120b"


class ConfigError(Exception):
    """Configuration is missing or invalid. Messages never contain values."""


class Settings(BaseModel):
    """Validated settings. Keys are masked when printed or logged."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    groq_api_key: SecretStr
    tavily_api_key: SecretStr


def load_settings(
    environ: Mapping[str, str] | None = None,
    env_file: Path | str | None = ".env",
) -> Settings:
    """Load settings from the environment, falling back to a ``.env`` file.

    Args:
        environ: Environment to read. Defaults to ``os.environ``.
        env_file: ``.env`` file, relative to the working directory. A missing
            file is ignored. ``None`` disables file loading.

    Raises:
        ConfigError: A key is missing, blank or contains unusable characters.
    """
    environ = os.environ if environ is None else environ
    file_values: Mapping[str, str | None] = {}
    if env_file is not None:
        # utf-8-sig tolerates the BOM that some Windows editors write.
        file_values = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)

    keys: dict[str, SecretStr] = {}
    problems: list[str] = []
    for name in ("GROQ_API_KEY", "TAVILY_API_KEY"):
        # A blank environment variable does not hide a value in the file.
        value = environ.get(name, "").strip() or (file_values.get(name) or "").strip()
        if not value:
            problems.append(f"{name} is missing or blank")
        elif not (value.isascii() and value.isprintable()) or " " in value:
            problems.append(f"{name} contains spaces or unsupported characters")
        else:
            keys[name.lower()] = SecretStr(value)

    if problems:
        raise ConfigError(
            "; ".join(problems) + ". Set it in the environment or in .env."
        )
    return Settings(**keys)
