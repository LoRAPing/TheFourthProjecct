import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from kant4.util import Settings, load_settings
from tests.app.builders import (
    apply_environment,
    build_app_environment,
    prepare_indexed_settings,
)


@pytest.fixture(autouse=True)
def restore_root_logger() -> Iterator[None]:
    root_logger = logging.getLogger()
    original_level = root_logger.level
    original_handlers = list(root_logger.handlers)
    yield
    for handler in list(root_logger.handlers):
        if handler not in original_handlers:
            root_logger.removeHandler(handler)
    root_logger.setLevel(original_level)


@pytest.fixture
def app_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    environment = build_app_environment(tmp_path)
    apply_environment(monkeypatch, environment)
    return environment


@pytest.fixture
def app_settings(app_environment: dict[str, str]) -> Settings:
    return load_settings(app_environment)


@pytest.fixture
def indexed_settings(
    app_environment: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> Settings:
    return prepare_indexed_settings(monkeypatch, app_environment)
