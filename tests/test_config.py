import json
import os
from pathlib import Path
from typing import Any

import pytest

from agent.config import load_config
from agent.engine import Engine
from agent.exceptions import ConfigError
from agent.usage import Usage

VALID: dict[str, Any] = {
    "frameworks": {"echo": {"type": "fakes:EchoFramework"}},
    "agents": {
        "helper": {
            "instructions": "Be brief.",
            "framework": "echo",
            "models": ["small", "large"],
            "default_model": "small",
        }
    },
}


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep variables loaded from .env files from leaking between tests."""
    monkeypatch.setattr(os, "environ", os.environ.copy())


def write_config(directory: Path, data: dict[str, Any]) -> Path:
    path = directory / "config.json"
    path.write_text(json.dumps(data))
    return path


def test_valid_file_loads_with_frameworks_agents_and_default_memory(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, VALID))

    assert config.frameworks == {"echo": {"type": "fakes:EchoFramework"}}
    assert config.agents["helper"].default_model == "small"
    assert config.memory == {"type": "in_memory"}


def test_dollar_brace_text_in_the_file_is_not_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PRICE", "5")
    agent = {**VALID["agents"]["helper"], "instructions": "Costs ${PRICE}."}

    config = load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent}}))

    assert config.agents["helper"].instructions == "Costs ${PRICE}."


def test_dotenv_next_to_the_config_is_loaded_into_the_environment(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SOME_API_KEY=from-dotenv\n")

    load_config(write_config(tmp_path, VALID))

    assert os.environ["SOME_API_KEY"] == "from-dotenv"


def test_real_environment_wins_over_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("SOME_API_KEY=from-dotenv\n")
    monkeypatch.setenv("SOME_API_KEY", "from-shell")

    load_config(write_config(tmp_path, VALID))

    assert os.environ["SOME_API_KEY"] == "from-shell"


def test_missing_file_raises_config_error_naming_the_path(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"nope\.json"):
        load_config(tmp_path / "nope.json")


def test_invalid_json_raises_config_error_with_the_position(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"agents": ')

    with pytest.raises(ConfigError, match=r"not valid JSON.*line 1"):
        load_config(path)


def test_unknown_top_level_key_raises_config_error_naming_it(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="agnets"):
        load_config(write_config(tmp_path, {**VALID, "agnets": {}}))


def test_agent_naming_an_unknown_framework_fails_at_load(tmp_path: Path) -> None:
    agent = {**VALID["agents"]["helper"], "framework": "nowhere"}

    with pytest.raises(ConfigError, match=r"helper.*nowhere"):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent}}))


def test_invalid_value_raises_config_error_naming_where_it_is(tmp_path: Path) -> None:
    agent = {k: v for k, v in VALID["agents"]["helper"].items() if k != "instructions"}

    with pytest.raises(ConfigError, match=r"agents\.helper\.instructions"):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent}}))


async def test_engine_built_from_a_config_file_runs_a_turn(tmp_path: Path) -> None:
    engine = Engine.from_config(load_config(write_config(tmp_path, VALID)))
    session_id = await engine.create_session()

    turn = await engine.send_turn(session_id, "hi", agent="helper")

    assert turn.response[0].parts[0].text == "echo: hi"
    assert await engine.usage(session_id) == Usage(input_tokens=10, output_tokens=5)


def test_non_string_values_pass_through_untouched(tmp_path: Path) -> None:
    echo = {"type": "fakes:EchoFramework", "retries": 3, "verbose": True, "limit": None}

    config = load_config(write_config(tmp_path, {**VALID, "frameworks": {"echo": echo}}))

    assert config.frameworks["echo"] == echo


def test_binary_file_raises_config_error(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(b"\xff\xfe\x00bad")

    with pytest.raises(ConfigError, match=r"Cannot read config file"):
        load_config(path)


def test_errors_spanning_several_fields_are_located_and_free_of_pydantic_noise(
    tmp_path: Path,
) -> None:
    agent = {**VALID["agents"]["helper"], "framework": "nowhere"}

    with pytest.raises(ConfigError) as raised:
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent}}))

    assert "\n  config: Agent 'helper' names unknown framework 'nowhere'" in str(raised.value)
