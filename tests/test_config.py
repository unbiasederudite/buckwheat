import json
import os
from pathlib import Path
from typing import Any

import litellm
import pytest

import sample_library
from agent.config import load_config
from agent.engine import Engine
from agent.exceptions import ConfigError
from agent.usage import Usage

VALID: dict[str, Any] = {
    "models": {
        "small": {"litellm_model_id": "test/small"},
        "large": {"litellm_model_id": "test/large", "litellm_params": {"temperature": 0.2}},
    },
    "frameworks": {"echo": {"type": "fakes:EchoFramework"}},
    "agents": {
        "helper": {
            "instructions": "Be brief.",
            "framework_name": "echo",
            "allowed_model_names": ["small", "large"],
            "default_model_name": "small",
        }
    },
}


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep variables loaded from .env files from leaking between tests."""
    monkeypatch.setattr(os, "environ", os.environ.copy())


def write_config(directory: Path, config_data: dict[str, Any]) -> Path:
    path = directory / "config.json"
    path.write_text(json.dumps(config_data))
    return path


def test_valid_file_loads_with_frameworks_agents_and_default_memory(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, VALID))

    assert config.frameworks == {"echo": {"type": "fakes:EchoFramework"}}
    assert config.models["large"].litellm_model_id == "test/large"
    assert config.models["large"].litellm_params == {"temperature": 0.2}
    assert config.models["small"].litellm_params == {}
    assert config.agents["helper"].default_model_name == "small"
    assert config.memory == {"type": "in_memory"}


def test_dollar_brace_text_in_the_file_is_not_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PRICE", "5")
    agent_entry = {**VALID["agents"]["helper"], "instructions": "Costs ${PRICE}."}

    config = load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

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

    with pytest.raises(ConfigError, match=r"Invalid JSON in config file.*line 1"):
        load_config(path)


def test_unknown_top_level_key_raises_config_error_naming_it(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="agnets"):
        load_config(write_config(tmp_path, {**VALID, "agnets": {}}))


def test_agent_naming_an_unknown_framework_fails_at_load(tmp_path: Path) -> None:
    agent_entry = {**VALID["agents"]["helper"], "framework_name": "nowhere"}

    with pytest.raises(ConfigError, match=r"helper.*nowhere"):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))


def test_invalid_value_raises_config_error_naming_where_it_is(tmp_path: Path) -> None:
    agent_entry = {
        key: value for key, value in VALID["agents"]["helper"].items() if key != "instructions"
    }

    with pytest.raises(ConfigError, match=r"agents\.helper\.instructions"):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))


async def test_engine_built_from_a_config_file_runs_a_turn(tmp_path: Path) -> None:
    engine = Engine.from_config(load_config(write_config(tmp_path, VALID)))
    session_id = await engine.create_session()

    turn = await engine.send_turn(session_id, "hi", agent_name="helper")

    assert turn.response_messages[0].parts[0].text == "echo: hi"
    assert await engine.usage(session_id) == Usage(input_tokens=10, output_tokens=5)


def test_non_string_values_pass_through_untouched(tmp_path: Path) -> None:
    echo_entry = {"type": "fakes:EchoFramework", "retries": 3, "verbose": True, "limit": None}

    config = load_config(write_config(tmp_path, {**VALID, "frameworks": {"echo": echo_entry}}))

    assert config.frameworks["echo"] == echo_entry


def test_binary_file_raises_config_error(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(b"\xff\xfe\x00bad")

    with pytest.raises(ConfigError, match=r"Cannot read config file"):
        load_config(path)


def test_errors_spanning_several_fields_are_located_and_free_of_pydantic_noise(
    tmp_path: Path,
) -> None:
    agent_entry = {**VALID["agents"]["helper"], "framework_name": "nowhere"}

    with pytest.raises(ConfigError) as raised:
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

    assert "\n  config: Agent 'helper' names unknown framework 'nowhere'" in str(raised.value)


def test_agent_naming_an_unknown_model_fails_at_load(tmp_path: Path) -> None:
    agent_entry = {**VALID["agents"]["helper"], "allowed_model_names": ["small", "gigantic"]}

    with pytest.raises(ConfigError, match=r"config: Agent 'helper' names unknown model 'gigantic'"):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))


async def test_config_using_the_completion_framework_runs_a_turn_with_a_mocked_model(
    tmp_path: Path,
) -> None:
    config_data = {
        "models": {
            "small": {
                "litellm_model_id": "openai/gpt-4o",
                "litellm_params": {"mock_response": "hi from mock"},
            }
        },
        "frameworks": {"completion": {"type": "completion"}},
        "agents": {
            "helper": {
                "instructions": "Be brief.",
                "framework_name": "completion",
                "allowed_model_names": ["small"],
                "default_model_name": "small",
            }
        },
    }
    engine = Engine.from_config(load_config(write_config(tmp_path, config_data)))
    session_id = await engine.create_session()

    turn = await engine.send_turn(session_id, "hi", agent_name="helper")

    assert turn.response_messages[0].parts[0].text == "hi from mock"
    assert turn.usage == Usage(input_tokens=10, output_tokens=20)


def test_library_settings_from_the_file_are_applied_when_building_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sample_library, "verbose", False)
    config_data = {**VALID, "library_settings": {"sample_library": {"verbose": True}}}

    Engine.from_config(load_config(write_config(tmp_path, config_data)))

    assert sample_library.verbose is True


def test_library_settings_default_to_none(tmp_path: Path) -> None:
    assert load_config(write_config(tmp_path, VALID)).library_settings == {}


def test_the_example_config_file_builds_an_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "suppress_debug_info", litellm.suppress_debug_info)
    example = Path(__file__).parent.parent / "config.example.json"

    Engine.from_config(load_config(example))
