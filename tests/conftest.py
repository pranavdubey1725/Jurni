"""Keep integration tests off unless explicitly requested."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-integration",
        action="store_true",
        help="run tests that call real APIs and use free-tier quota",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("--run-integration"):
        return
    skip = pytest.mark.skip(reason="needs --run-integration (calls real APIs)")
    for item in items:
        if item.get_closest_marker("integration"):
            item.add_marker(skip)
