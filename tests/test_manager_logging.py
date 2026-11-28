"""The events of the application and of its Sessions: startup and a new Session."""

import logging
from pathlib import Path

import pytest

from agent.bootstrap import build_session_manager
from agent.config import load_config
from config_support import VALID, write_config
from log_support import events


async def test_startup_says_what_was_built_by_name(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="agent")

    build_session_manager(load_config(write_config(tmp_path, VALID)))

    found = events(caplog)["startup"]
    assert found.name == "agent.bootstrap"
    assert found.agent_names == ["helper"]  # type: ignore[attr-defined]
    assert found.model_names == ["small", "large"]  # type: ignore[attr-defined]
    assert found.tool_names == []  # type: ignore[attr-defined]
    assert found.compaction is None  # type: ignore[attr-defined]
    assert found.memory == "InMemoryMemory"  # type: ignore[attr-defined]


async def test_a_new_session_is_logged_with_its_id_and_agent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    manager = build_session_manager(load_config(write_config(tmp_path, VALID)))
    caplog.set_level(logging.INFO, logger="agent")

    session = await manager.create_session("helper")

    found = events(caplog)["session_created"]
    assert found.name == "agent.manager"
    assert (found.session_id, found.agent_name) == (session.session_id, "helper")  # type: ignore[attr-defined]
