import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import litellm
import pytest

import sample_library
from agent.bootstrap import build_session_manager
from agent.compaction.summarize import SummarizeCompaction
from agent.config import Config, load_config
from agent.exceptions import ConfigError
from agent.memory.in_memory import InMemoryMemory
from agent.messages import ToolResultPart
from agent.tools.python import PythonTool
from agent.usage import Usage
from fakes import EchoAgent, fake_litellm, litellm_reply, litellm_tool_call

VALID: dict[str, Any] = {
    "memory": {"type": "in_memory"},
    "models": {
        "small": {"litellm_model_id": "test/small"},
        "large": {"litellm_model_id": "test/large", "litellm_params": {"temperature": 0.2}},
    },
    "agents": {
        "helper": {
            "type": "fakes:EchoAgent",
            "instructions": "Be brief.",
            "model_name": "small",
        }
    },
}


def write_config(directory: Path, config_data: dict[str, Any]) -> Path:
    path = directory / "config.json"
    path.write_text(json.dumps(config_data))
    return path


def test_a_config_without_a_memory_section_is_rejected(tmp_path: Path) -> None:
    config_data = {key: value for key, value in VALID.items() if key != "memory"}

    with pytest.raises(ConfigError, match=r"memory\s+Field required"):
        load_config(write_config(tmp_path, config_data))


def test_valid_file_loads_with_agents_and_memory(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, VALID))

    assert isinstance(config.agents["helper"], EchoAgent)
    assert config.models["large"].litellm_model_id == "test/large"
    assert config.models["large"].litellm_params == {"temperature": 0.2}
    assert config.models["small"].litellm_params == {}
    assert config.agents["helper"].model_name == "small"
    assert isinstance(config.memory, InMemoryMemory)


def test_dollar_brace_text_in_the_file_is_not_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PRICE", "5")
    agent_entry = {**VALID["agents"]["helper"], "instructions": "Costs ${PRICE}."}

    config = load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

    assert config.agents["helper"].instructions == "Costs ${PRICE}."


def test_loading_a_config_does_not_touch_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("SOME_API_KEY=from-dotenv\n")

    load_config(write_config(tmp_path, VALID))

    assert "SOME_API_KEY" not in os.environ


def test_missing_file_raises_config_error_naming_the_path(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"nope\.json"):
        load_config(tmp_path / "nope.json")


def test_invalid_json_raises_config_error_with_the_position(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"agents": ')

    with pytest.raises(ConfigError, match=r"Invalid config file [\s\S]*Invalid JSON[\s\S]*line 1"):
        load_config(path)


def test_unknown_top_level_key_raises_config_error_naming_it(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="agnets"):
        load_config(write_config(tmp_path, {**VALID, "agnets": {}}))


def test_invalid_value_raises_config_error_naming_where_it_is(tmp_path: Path) -> None:
    agent_entry = {
        key: value for key, value in VALID["agents"]["helper"].items() if key != "instructions"
    }

    with pytest.raises(ConfigError, match=r"agents\.helper\.instructions"):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))


def test_an_agent_entry_with_an_unknown_key_fails_at_load_naming_it(tmp_path: Path) -> None:
    agent_entry = {**VALID["agents"]["helper"], "litellm_param": {"temperature": 0}}

    with pytest.raises(ConfigError, match=r"agents\.helper\.litellm_param"):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))


def test_an_agent_entry_without_a_type_fails_at_load_naming_it(tmp_path: Path) -> None:
    agent_entry = {key: value for key, value in VALID["agents"]["helper"].items() if key != "type"}

    with pytest.raises(ConfigError, match=r"agents\.helper[\s\S]*Missing 'type'"):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))


def test_an_agent_entry_with_an_unknown_type_fails_at_load(tmp_path: Path) -> None:
    agent_entry = {**VALID["agents"]["helper"], "type": "langgrph"}

    expected = r"Unknown type 'langgrph'"
    with pytest.raises(ConfigError, match=expected):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))


def test_a_memory_entry_without_a_type_fails_at_load_naming_where(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"memory\s+Value error, Missing 'type'"):
        load_config(write_config(tmp_path, {**VALID, "memory": {}}))


def test_a_value_in_the_wrong_place_is_named_but_never_echoed(tmp_path: Path) -> None:
    agent_entry = {**VALID["agents"]["helper"], "api_key": "sk-NOT-TO-BE-SHOWN"}

    with pytest.raises(ConfigError, match=r"agents\.helper\.api_key") as raised:
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

    assert "NOT-TO-BE-SHOWN" not in str(raised.value)


def test_a_model_entry_with_an_unknown_key_fails_at_load_naming_it(tmp_path: Path) -> None:
    models = {"small": {"litellm_model_id": "test/small", "litellm_prams": {}}}

    with pytest.raises(ConfigError, match=r"models\.small\.litellm_prams"):
        load_config(write_config(tmp_path, {**VALID, "models": models}))


async def test_session_manager_built_from_a_config_file_runs_a_turn(tmp_path: Path) -> None:
    manager = build_session_manager(load_config(write_config(tmp_path, VALID)))
    session = await manager.create_session("helper")

    turn = await session.send_turn("hi")

    assert turn.response_messages[0].text == "echo: hi"
    assert await session.usage() == Usage(input_tokens=10, output_tokens=5)


def test_a_memory_entry_with_an_unknown_key_fails_at_load_naming_it(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"memory\.retries\s+Extra inputs"):
        load_config(
            write_config(tmp_path, {**VALID, "memory": {"type": "in_memory", "retries": 3}})
        )


def test_an_agent_that_fails_its_startup_check_stops_the_build_naming_the_agent(
    tmp_path: Path,
) -> None:
    agent_entry = {
        **VALID["agents"]["helper"],
        "type": "langgraph",
        "entrypoint": "examples.simple_agent:nowhere",
    }
    config = load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

    with pytest.raises(ConfigError, match=r"Cannot set up agents\.helper: Cannot load"):
        build_session_manager(config)


def test_a_dumped_config_keeps_the_fields_of_each_plugin(tmp_path: Path) -> None:
    agent_entry = {
        "type": "langgraph",
        "instructions": "Be brief.",
        "model_name": "small",
        "entrypoint": "sample_graphs:build_single",
    }
    config = load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

    assert config.model_dump()["agents"]["helper"]["entrypoint"] == "sample_graphs:build_single"


def test_plugins_lists_the_memory_and_the_agents_by_their_location(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, VALID))

    plugins = config.plugins()

    assert list(plugins) == ["memory", "agents.helper"]
    assert plugins["memory"] is config.memory
    assert plugins["agents.helper"] is config.agents["helper"]


def test_a_memory_that_fails_its_startup_check_stops_the_build_naming_it(tmp_path: Path) -> None:
    memory_entry = {"type": "fakes:BrokenSetupMemory"}
    config = load_config(write_config(tmp_path, {**VALID, "memory": memory_entry}))

    with pytest.raises(ConfigError, match=r"Cannot set up memory: no disk"):
        build_session_manager(config)


def test_binary_file_raises_config_error(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(b"\xff\xfe\x00bad")

    with pytest.raises(ConfigError, match=r"Invalid config file [\s\S]*Invalid JSON"):
        load_config(path)


def test_a_problem_spanning_several_fields_names_the_agent_and_the_model(
    tmp_path: Path,
) -> None:
    agent_entry = {**VALID["agents"]["helper"], "model_name": "gigantic"}

    with pytest.raises(ConfigError) as raised:
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

    assert "Agent 'helper' names unknown model 'gigantic'" in str(raised.value)


async def test_config_using_the_langgraph_agent_runs_a_turn_with_a_mocked_model(
    tmp_path: Path,
) -> None:
    config_data = {
        "memory": {"type": "in_memory"},
        "models": {
            "small": {
                "litellm_model_id": "openai/gpt-4o",
                "litellm_params": {"mock_response": "hi from mock"},
            }
        },
        "agents": {
            "helper": {
                "type": "langgraph",
                "instructions": "Be brief.",
                "model_name": "small",
                "entrypoint": "sample_graphs:build_single",
            }
        },
    }
    manager = build_session_manager(load_config(write_config(tmp_path, config_data)))
    session = await manager.create_session("helper")

    turn = await session.send_turn("hi")

    assert turn.response_messages[0].text == "hi from mock"
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (10, 20)
    assert turn.cost.usd is not None
    assert turn.cost.usd > 0


def test_library_settings_from_the_file_are_applied_when_building_the_session_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sample_library, "verbose", False)
    config_data = {**VALID, "library_settings": {"sample_library": {"verbose": True}}}

    build_session_manager(load_config(write_config(tmp_path, config_data)))

    assert sample_library.verbose is True


def test_library_settings_are_applied_before_the_plugins_are_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sample_library, "verbose", False)
    config_data = {
        **VALID,
        "memory": {"type": "fakes:SettingReaderMemory"},
        "library_settings": {"sample_library": {"verbose": True}},
    }
    config = load_config(write_config(tmp_path, config_data))

    build_session_manager(config)

    assert config.memory.seen == [True]  # type: ignore[attr-defined]


def test_library_settings_default_to_empty(tmp_path: Path) -> None:
    assert load_config(write_config(tmp_path, VALID)).library_settings == {}


@pytest.fixture
def example_config(monkeypatch: pytest.MonkeyPatch) -> Config:
    """The example config, with the LiteLLM setting that building a manager sets restored after."""
    monkeypatch.setattr(litellm, "suppress_debug_info", litellm.suppress_debug_info)
    return load_config(Path(__file__).parent.parent / "config.example.json")


async def test_the_example_config_file_builds_a_working_session_manager(
    example_config: Config,
) -> None:
    config = example_config
    manager = build_session_manager(config)

    assert set(config.agents) == {"simple_agent"}
    session = await manager.create_session("simple_agent")
    assert await session.history() == []


async def test_the_example_agent_runs_a_turn_with_a_mocked_model(example_config: Config) -> None:
    mocked = {
        name: model.with_params({"mock_response": "from the example"})
        for name, model in example_config.models.items()
    }
    manager = build_session_manager(example_config.model_copy(update={"models": mocked}))
    session = await manager.create_session("simple_agent")

    turn = await session.send_turn("hi")

    assert turn.response_messages[0].text == "from the example"
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (10, 20)


async def test_the_example_agent_answers_a_turn_that_offers_no_tools(
    monkeypatch: pytest.MonkeyPatch, example_config: Config
) -> None:
    requests = fake_litellm(monkeypatch, litellm_reply("Hello."))
    session = await build_session_manager(example_config).create_session("simple_agent")

    turn = await session.send_turn("hi", offered_tool_names=[])

    assert turn.response_messages[0].text == "Hello."
    assert "tools" not in requests[0]


async def test_the_example_agent_runs_its_tool_with_a_mocked_model(
    monkeypatch: pytest.MonkeyPatch, example_config: Config
) -> None:
    call = litellm_tool_call("c1", "current_time", '{"timezone": "Europe/Kyiv"}')
    fake_litellm(
        monkeypatch, litellm_reply(None, tool_calls=[call]), litellm_reply("It is 14:05 in Kyiv.")
    )
    manager = build_session_manager(example_config)
    session = await manager.create_session("simple_agent")

    turn = await session.send_turn("What time is it in Kyiv?")

    assert turn.offered_tool_names == ["current_time"]
    assert [message.role for message in turn.response_messages] == [
        "assistant",
        "tool",
        "assistant",
    ]
    result = turn.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert not result.is_error
    assert datetime.fromisoformat(result.text).utcoffset() is not None
    assert turn.response_messages[2].text == "It is 14:05 in Kyiv."


TOOL_ENTRY = {"type": "python", "path": "tool_samples:add"}


def test_tools_load_by_name_and_agents_name_the_ones_they_use(tmp_path: Path) -> None:
    agent_entry = {**VALID["agents"]["helper"], "tool_names": ["add"]}
    config_data = {**VALID, "tools": {"add": TOOL_ENTRY}, "agents": {"helper": agent_entry}}

    config = load_config(write_config(tmp_path, config_data))

    assert isinstance(config.tools["add"], PythonTool)
    assert config.agents["helper"].tool_names == ["add"]


def test_tools_and_tool_names_default_to_empty(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, VALID))

    assert config.tools == {}
    assert config.agents["helper"].tool_names == []


def test_an_agent_naming_an_unknown_tool_fails_at_load_naming_both(tmp_path: Path) -> None:
    agent_entry = {**VALID["agents"]["helper"], "tool_names": ["nowhere"]}

    with pytest.raises(ConfigError, match="Agent 'helper' names unknown tool 'nowhere'"):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))


def test_a_tool_entry_without_a_type_fails_at_load_naming_where(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"tools\.add"):
        load_config(write_config(tmp_path, {**VALID, "tools": {"add": {"path": "x:y"}}}))


def test_plugins_lists_the_tools_by_their_location(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, {**VALID, "tools": {"add": TOOL_ENTRY}}))

    plugins = config.plugins()

    assert list(plugins) == ["memory", "tools.add", "agents.helper"]
    assert plugins["tools.add"] is config.tools["add"]


def test_a_tool_that_fails_its_startup_check_stops_the_build_naming_the_tool(
    tmp_path: Path,
) -> None:
    tool_entry = {"type": "python", "path": "tool_samples:no_hint"}
    config = load_config(write_config(tmp_path, {**VALID, "tools": {"bad": tool_entry}}))

    with pytest.raises(ConfigError, match=r"Cannot set up tools\.bad: Invalid 'path'"):
        build_session_manager(config)


COMPACTION = {
    "type": "summarize",
    "model_name": "small",
    "instructions": "Summarize.",
    "threshold": 0.7,
    "keep_recent_turns": 3,
}


def with_compaction(compaction: dict[str, Any], **models: Any) -> dict[str, Any]:
    window = {"litellm_model_id": "test/small", "context_window": 8000}
    known = {"small": window, "large": {**window, "litellm_model_id": "test/large"}}
    return {**VALID, "models": {**known, **models}, "compaction": compaction}


def test_a_compaction_section_picks_its_plugin_by_type(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, with_compaction(COMPACTION)))

    assert isinstance(config.compaction, SummarizeCompaction)
    assert (config.compaction.threshold, config.compaction.keep_recent_turns) == (0.7, 3)


def test_the_model_params_of_a_compaction_are_read_and_empty_when_not_set(tmp_path: Path) -> None:
    plain = load_config(write_config(tmp_path, with_compaction(COMPACTION)))
    params = {"temperature": 0, "max_tokens": 300}
    given = load_config(
        write_config(tmp_path, with_compaction({**COMPACTION, "model_params": params}))
    )

    assert plain.compaction is not None
    assert given.compaction is not None
    assert plain.compaction.model_params == {}
    assert given.compaction.model_params == params


def test_a_compaction_that_names_an_unknown_model_is_rejected_at_load(tmp_path: Path) -> None:
    entry = {**COMPACTION, "model_name": "nonsense"}

    with pytest.raises(ConfigError, match="Compaction names unknown model 'nonsense'"):
        load_config(write_config(tmp_path, with_compaction(entry)))


@pytest.mark.parametrize(
    "missing", ["model_name", "instructions", "threshold", "keep_recent_turns"]
)
def test_summarize_needs_all_its_fields(tmp_path: Path, missing: str) -> None:
    entry = {key: value for key, value in COMPACTION.items() if key != missing}

    with pytest.raises(ConfigError, match=missing):
        load_config(write_config(tmp_path, with_compaction(entry)))


def test_the_compaction_section_is_optional(tmp_path: Path) -> None:
    assert load_config(write_config(tmp_path, VALID)).compaction is None


def test_compaction_is_checked_and_handed_to_the_sessions(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, with_compaction(COMPACTION)))

    manager = build_session_manager(config)

    assert manager._compaction is config.compaction


def test_the_message_limit_is_none_when_not_set_and_handed_to_the_sessions(tmp_path: Path) -> None:
    assert load_config(write_config(tmp_path, VALID)).max_user_message_chars is None
    config = load_config(write_config(tmp_path, {**VALID, "max_user_message_chars": 300}))

    manager = build_session_manager(config)

    assert config.max_user_message_chars == 300
    assert manager._max_user_message_chars == 300


def test_a_message_limit_below_one_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="max_user_message_chars"):
        load_config(write_config(tmp_path, {**VALID, "max_user_message_chars": 0}))


def test_a_tool_entry_may_set_its_timeout(tmp_path: Path) -> None:
    entry = {**TOOL_ENTRY, "timeout": 2.5}
    config = load_config(
        write_config(tmp_path, {**VALID, "tools": {"add": entry, "other": TOOL_ENTRY}})
    )

    assert config.tools["add"].timeout == 2.5
    assert config.tools["other"].timeout is None


def test_a_tool_entry_may_set_its_result_limit(tmp_path: Path) -> None:
    entry = {**TOOL_ENTRY, "max_result_chars": 300}
    config = load_config(
        write_config(tmp_path, {**VALID, "tools": {"add": entry, "other": TOOL_ENTRY}})
    )

    assert config.tools["add"].max_result_chars == 300
    assert config.tools["other"].max_result_chars is None


def test_a_tool_result_limit_below_one_is_rejected(tmp_path: Path) -> None:
    entry = {**TOOL_ENTRY, "max_result_chars": 0}

    with pytest.raises(ConfigError, match="max_result_chars"):
        load_config(write_config(tmp_path, {**VALID, "tools": {"add": entry}}))


def test_without_compaction_a_model_needs_no_context_window(tmp_path: Path) -> None:
    build_session_manager(load_config(write_config(tmp_path, VALID)))
