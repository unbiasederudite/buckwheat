"""Tests of loading a configuration and building a Harness from it."""

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from buckwheat.bootstrap import build_harness
from buckwheat.compactors.base import Compactor
from buckwheat.compactors.summarize import SummarizeCompactor
from buckwheat.config import Config, load_config
from buckwheat.exceptions import ConfigError
from buckwheat.message import ToolResultPart
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.python import PythonTool
from config_support import VALID, write_config
from fakes import (
    EchoAgent,
    fake_litellm,
    litellm_response,
    litellm_tool_call,
    make_session,
    start_session,
)


def test_a_config_without_a_session_store_section_is_rejected(tmp_path: Path) -> None:
    config_data = {key: value for key, value in VALID.items() if key != "session_store"}

    with pytest.raises(ConfigError, match=r"session_store\s+Field required"):
        load_config(write_config(tmp_path, config_data))


def test_valid_file_loads_with_agents_and_session_store(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, VALID))

    assert isinstance(config.agents["helper"], EchoAgent)
    assert config.models["large"].litellm_id == "test/large"
    assert config.models["large"].litellm_params == {"temperature": 0.2}
    assert config.models["small"].litellm_params == {}
    assert config.agents["helper"].model == config.models["small"]
    assert isinstance(config.session_store, InMemorySessionStore)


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


def test_a_session_store_entry_without_a_type_fails_at_load_naming_where(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"session_store\s+Value error, Missing 'type'"):
        load_config(write_config(tmp_path, {**VALID, "session_store": {}}))


def test_a_value_in_the_wrong_place_is_named_but_never_echoed(tmp_path: Path) -> None:
    agent_entry = {**VALID["agents"]["helper"], "api_key": "sk-NOT-TO-BE-SHOWN"}

    with pytest.raises(ConfigError, match=r"agents\.helper\.api_key") as raised:
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

    assert "NOT-TO-BE-SHOWN" not in str(raised.value)


def test_a_model_entry_with_an_unknown_key_fails_at_load_naming_it(tmp_path: Path) -> None:
    models = {"small": {"litellm_id": "test/small", "litellm_prams": {}}}

    with pytest.raises(ConfigError, match=r"models\.small\.litellm_prams"):
        load_config(write_config(tmp_path, {**VALID, "models": models}))


async def test_harness_built_from_a_config_file_runs_a_turn(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, VALID))
    session = await start_session(build_harness(config), config.agents["helper"])

    turn = await session.run_turn("hi")

    assert turn.response_messages[0].text == "echo: hi"
    spent = await session.get_spend()
    assert (spent.input_tokens, spent.output_tokens) == (10, 5)


def test_a_session_store_entry_with_an_unknown_key_fails_at_load_naming_it(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"session_store\.retries\s+Extra inputs"):
        load_config(
            write_config(tmp_path, {**VALID, "session_store": {"type": "in_memory", "retries": 3}})
        )


def test_an_agent_that_fails_its_startup_check_stops_the_build_naming_the_agent(
    tmp_path: Path,
) -> None:
    agent_entry = {
        **VALID["agents"]["helper"],
        "type": "langgraph",
        "entrypoint": "examples.quick_start.simple_agent:nowhere",
    }
    config = load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

    with pytest.raises(
        ConfigError,
        match=r"Cannot set up agents\.helper "
        r"\(Caused by ConfigError: Cannot load",
    ):
        build_harness(config)


def test_a_dumped_config_keeps_the_fields_of_each_plugin(tmp_path: Path) -> None:
    agent_entry = {
        "type": "langgraph",
        "instructions": "Be brief.",
        "model": "small",
        "entrypoint": "sample_graphs:build_single",
    }
    config = load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

    assert config.model_dump()["agents"]["helper"]["entrypoint"] == "sample_graphs:build_single"


def test_a_session_store_that_fails_its_startup_check_stops_the_build_naming_it(
    tmp_path: Path,
) -> None:
    memory_entry = {"type": "fakes:BrokenSetupStore"}
    config = load_config(write_config(tmp_path, {**VALID, "session_store": memory_entry}))

    with pytest.raises(
        ConfigError,
        match=r"Cannot set up session_store \(Caused by ConfigError: no disk",
    ):
        build_harness(config)


def test_binary_file_raises_config_error(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(b"\xff\xfe\x00bad")

    with pytest.raises(ConfigError, match=r"Invalid config file [\s\S]*Invalid JSON"):
        load_config(path)


def test_a_problem_spanning_several_fields_names_the_agent_and_the_model(
    tmp_path: Path,
) -> None:
    agent_entry = {**VALID["agents"]["helper"], "model": "gigantic"}

    with pytest.raises(ConfigError) as raised:
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))

    assert "Agent 'helper' names unknown model 'gigantic'" in str(raised.value)


async def test_config_using_the_langgraph_agent_runs_a_turn_with_a_mocked_model(
    tmp_path: Path,
) -> None:
    config_data = {
        "session_store": {"type": "in_memory"},
        "models": {
            "small": {
                "litellm_id": "openai/gpt-4o",
                "litellm_params": {"mock_response": "hi from mock"},
            }
        },
        "agents": {
            "helper": {
                "type": "langgraph",
                "instructions": "Be brief.",
                "model": "small",
                "entrypoint": "sample_graphs:build_single",
            }
        },
    }
    config = load_config(write_config(tmp_path, config_data))
    session = await start_session(build_harness(config), config.agents["helper"])

    turn = await session.run_turn("hi")

    assert turn.response_messages[0].text == "hi from mock"
    assert (turn.spend.input_tokens, turn.spend.output_tokens) == (10, 20)
    assert turn.spend.cost_usd is not None
    assert turn.spend.cost_usd > 0


@pytest.fixture
def example_config() -> Config:
    """The example config."""
    return load_config(Path(__file__).parent.parent / "examples" / "quick_start" / "config.json")


async def test_the_example_config_file_builds_a_working_harness(
    example_config: Config,
) -> None:
    config = example_config
    harness = build_harness(config)

    assert set(config.agents) == {"simple_agent"}
    session = await start_session(harness, config.agents["simple_agent"])
    assert await session.get_messages() == []


async def test_the_example_agent_runs_a_turn_with_a_mocked_model(example_config: Config) -> None:
    agent = example_config.agents["simple_agent"]
    mocked = agent.model_copy(
        update={"model": agent.model.with_params({"mock_response": "from the example"})}
    )
    session = await make_session(mocked)

    turn = await session.run_turn("hi")

    assert turn.response_messages[0].text == "from the example"
    assert (turn.spend.input_tokens, turn.spend.output_tokens) == (10, 20)


async def test_the_example_agent_answers_a_turn_that_offers_no_tools(
    monkeypatch: pytest.MonkeyPatch, example_config: Config
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("Hello."))
    session = await start_session(
        build_harness(example_config), example_config.agents["simple_agent"]
    )

    turn = await session.run_turn("hi", tools=[])

    assert turn.response_messages[0].text == "Hello."
    assert "tools" not in requests[0]


async def test_the_example_agent_runs_its_tool_with_a_mocked_model(
    monkeypatch: pytest.MonkeyPatch, example_config: Config
) -> None:
    call = litellm_tool_call("c1", "current_time", '{"timezone": "Europe/Kyiv"}')
    fake_litellm(
        monkeypatch,
        litellm_response(None, tool_calls=[call]),
        litellm_response("It is 14:05 in Kyiv."),
    )
    session = await start_session(
        build_harness(example_config), example_config.agents["simple_agent"]
    )

    turn = await session.run_turn("What time is it in Kyiv?")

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


TOOL_ENTRY = {"type": "python", "function": "tool_samples:add"}


def test_tools_load_by_name_and_agents_name_the_ones_they_use(tmp_path: Path) -> None:
    agent_entry = {**VALID["agents"]["helper"], "tools": ["add"]}
    config_data = {**VALID, "tools": {"add": TOOL_ENTRY}, "agents": {"helper": agent_entry}}

    config = load_config(write_config(tmp_path, config_data))

    assert isinstance(config.tools["add"], PythonTool)
    assert config.agents["helper"].tools == [config.tools["add"]]


def test_tools_and_an_agents_tools_default_to_empty(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, VALID))

    assert config.tools == {}
    assert config.agents["helper"].tools == []


def test_an_agent_naming_an_unknown_tool_fails_at_load_naming_both(tmp_path: Path) -> None:
    agent_entry = {**VALID["agents"]["helper"], "tools": ["nowhere"]}

    with pytest.raises(ConfigError, match="Agent 'helper' names unknown tool 'nowhere'"):
        load_config(write_config(tmp_path, {**VALID, "agents": {"helper": agent_entry}}))


def test_a_tool_entry_without_a_type_fails_at_load_naming_where(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"tools\.add"):
        load_config(write_config(tmp_path, {**VALID, "tools": {"add": {"path": "x:y"}}}))


def test_a_tool_that_fails_its_startup_check_stops_the_build_naming_the_tool(
    tmp_path: Path,
) -> None:
    tool_entry = {"type": "python", "function": "tool_samples:no_hint"}
    config = load_config(write_config(tmp_path, {**VALID, "tools": {"bad": tool_entry}}))

    with pytest.raises(
        ConfigError,
        match=r"Cannot set up tools\.bad "
        r"\(Caused by ConfigError: Invalid 'function'",
    ):
        build_harness(config)


COMPACTOR = {
    "type": "summarize",
    "model": "small",
    "instructions": "Summarize.",
    "threshold": 0.7,
    "keep_recent_turns": 3,
}


def with_compactor(compactor: dict[str, Any], **models: Any) -> dict[str, Any]:
    window = {"litellm_id": "test/small", "context_window": 8000}
    known = {"small": window, "large": {**window, "litellm_id": "test/large"}}
    agents = {name: {**entry, "compactor": compactor} for name, entry in VALID["agents"].items()}
    return {**VALID, "models": {**known, **models}, "agents": agents}


def helper_compactor(config: Config) -> Compactor | None:
    return config.agents["helper"].compactor


def test_the_compaction_of_an_agent_picks_its_plugin_by_type(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, with_compactor(COMPACTOR)))

    compactor = helper_compactor(config)
    assert isinstance(compactor, SummarizeCompactor)
    assert (compactor.threshold, compactor.keep_recent_turns) == (0.7, 3)


def test_the_model_params_of_a_compaction_are_read_and_empty_when_not_set(tmp_path: Path) -> None:
    plain = load_config(write_config(tmp_path, with_compactor(COMPACTOR)))
    params = {"temperature": 0, "max_tokens": 300}
    given = load_config(
        write_config(tmp_path, with_compactor({**COMPACTOR, "model_params": params}))
    )

    assert helper_compactor(plain) is not None
    assert helper_compactor(given) is not None
    assert helper_compactor(plain).model_params == {}  # type: ignore[union-attr]
    assert helper_compactor(given).model_params == params  # type: ignore[union-attr]


def test_a_compaction_that_names_an_unknown_model_is_rejected_at_load(tmp_path: Path) -> None:
    entry = {**COMPACTOR, "model": "nonsense"}

    with pytest.raises(
        ConfigError, match="Agent 'helper' compactor names unknown model 'nonsense'"
    ):
        load_config(write_config(tmp_path, with_compactor(entry)))


@pytest.mark.parametrize("missing", ["instructions", "threshold", "keep_recent_turns"])
def test_summarize_needs_all_its_fields(tmp_path: Path, missing: str) -> None:
    entry = {key: value for key, value in COMPACTOR.items() if key != missing}

    with pytest.raises(ConfigError, match=missing):
        load_config(write_config(tmp_path, with_compactor(entry)))


def test_summarize_without_a_model_uses_the_model_of_the_turn(tmp_path: Path) -> None:
    entry = {key: value for key, value in COMPACTOR.items() if key != "model"}

    config = load_config(write_config(tmp_path, with_compactor(entry)))

    compactor = helper_compactor(config)
    assert compactor is not None
    assert compactor.model is None


def test_the_compaction_of_an_agent_is_optional(tmp_path: Path) -> None:
    assert helper_compactor(load_config(write_config(tmp_path, VALID))) is None


def test_each_agent_has_its_own_compaction(tmp_path: Path) -> None:
    data = with_compactor(COMPACTOR)
    data["agents"]["other"] = {
        **VALID["agents"]["helper"],
        "compactor": {**COMPACTOR, "threshold": 0.5},
    }

    config = load_config(write_config(tmp_path, data))

    assert [config.agents[name].compactor.threshold for name in ("helper", "other")] == [0.7, 0.5]  # type: ignore[union-attr]


def test_a_top_level_compaction_is_no_longer_accepted(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="compactor"):
        load_config(write_config(tmp_path, {**VALID, "compactor": COMPACTOR}))


def test_the_compaction_of_an_agent_is_checked_when_the_harness_is_built(tmp_path: Path) -> None:
    data = with_compactor({"type": "fakes:BrokenSetupCompactor"})

    with pytest.raises(ConfigError, match=r"Cannot set up agents\.helper\.compactor "):
        build_harness(load_config(write_config(tmp_path, data)))


def test_a_tool_is_named_by_its_key_in_the_configuration(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, {**VALID, "tools": {"plus": TOOL_ENTRY}}))

    assert config.tools["plus"].name == "plus"


def test_tools_that_are_not_an_object_are_rejected_at_load(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="tools"):
        load_config(write_config(tmp_path, {**VALID, "tools": ["add"]}))


def test_agents_that_are_not_an_object_are_rejected_at_load(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="agents"):
        load_config(write_config(tmp_path, {**VALID, "agents": ["helper"]}))


def test_a_tool_entry_cannot_set_its_own_name(tmp_path: Path) -> None:
    entry = {**TOOL_ENTRY, "name": "other"}

    with pytest.raises(ConfigError, match=r"Invalid 'name': it is the key of the entry"):
        load_config(write_config(tmp_path, {**VALID, "tools": {"plus": entry}}))


def test_the_removed_message_limit_is_rejected_as_an_unknown_setting(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="max_user_message_chars"):
        load_config(write_config(tmp_path, {**VALID, "max_user_message_chars": 300}))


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
    build_harness(load_config(write_config(tmp_path, VALID)))
