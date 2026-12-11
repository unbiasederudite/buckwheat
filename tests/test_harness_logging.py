"""The events of the application and of its Sessions: startup, a new and a deleted Session."""

import logging
from pathlib import Path

import pytest

from buckwheat.bootstrap import build_harness
from buckwheat.config import load_config
from config_support import VALID, write_config
from fakes import make_harness
from log_support import events


async def test_startup_says_what_was_built_by_name(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="buckwheat")

    build_harness(load_config(write_config(tmp_path, VALID)))

    found = events(caplog)["startup"]
    assert found.name == "buckwheat.bootstrap"
    assert found.agent_names == ["helper"]  # type: ignore[attr-defined]
    assert found.model_names == ["small", "large"]  # type: ignore[attr-defined]
    assert found.tool_names == []  # type: ignore[attr-defined]
    assert found.session_store == "InMemorySessionStore"  # type: ignore[attr-defined]


async def test_a_new_session_is_logged_with_its_id(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = load_config(write_config(tmp_path, VALID))
    harness = build_harness(config)
    caplog.set_level(logging.INFO, logger="buckwheat")

    session = await harness.create_session()

    found = events(caplog)["session_created"]
    assert found.name == "buckwheat.harness"
    assert found.session_id == session.id  # type: ignore[attr-defined]


async def test_deleting_a_session_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    harness = make_harness()
    session = await harness.create_session()
    caplog.set_level(logging.INFO, logger="buckwheat")

    await harness.delete_session(session.id)

    found = events(caplog)["session_deleted"]
    assert (found.name, found.levelno) == ("buckwheat.harness", logging.INFO)
    assert found.session_id == session.id  # type: ignore[attr-defined]
