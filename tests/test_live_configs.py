"""Real calls through config files, good and bad; opt-in with `make live`."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from buckwheat.bootstrap import build_harness
from buckwheat.config import load_config
from buckwheat.exceptions import ConfigError, TurnFailedError
from buckwheat.turn import Turn
from e2e_support import SINGLE
from fakes import SUMMARY_INSTRUCTIONS, by_model, start_session
from live_support import LIVE, example_config, named_model, open_config_session, tool_calls

pytestmark = LIVE

EXAMPLE = Path(__file__).parent.parent / "examples" / "quick_start" / "config.json"
SECRET = "sk-secret-123"  # noqa: S105


def tool_names_called(turn: Turn) -> list[str]:
    return [call.tool_name for call in tool_calls(turn)]


# --- good configs ---


async def test_the_shipped_example_config_runs_a_real_tool_turn_and_remembers_it(
    tmp_path: Path,
) -> None:
    config = load_config(EXAMPLE)
    session = await start_session(build_harness(config), config.agents["simple_agent"])

    first = await session.run_turn("Use the current_time tool for UTC. Reply with only the year.")
    second = await session.run_turn("What did I just ask you for? Answer in five words.")

    assert "current_time" in tool_names_called(first)
    assert first.response_messages
    assert str(datetime.now(UTC).year) in first.response_messages[-1].text
    assert first.spend.input_tokens > 0
    assert first.spend.cost_usd is not None
    assert second.response_messages
    assert len(await session.get_messages()) == 2 + len(first.response_messages) + len(
        second.response_messages
    )
    assert (await session.get_spend()) == first.spend + second.spend


async def test_a_turn_can_pick_another_model_and_no_tools_and_spend_is_kept_per_model(
    tmp_path: Path,
) -> None:
    session = await open_config_session(tmp_path, example_config())

    on_small = await session.run_turn("Say hi.")
    on_large = await session.run_turn(
        "Use the current_time tool if you can, otherwise say 'no tool'.",
        model=named_model("large"),
        tools=[],
    )

    assert list(by_model(on_small)) != list(by_model(on_large))
    assert "gpt-4o-mini" in next(iter(by_model(on_small)))
    assert "gpt-4o" in next(iter(by_model(on_large)))
    assert tool_names_called(on_large) == []


async def test_the_example_compaction_block_summarizes_a_long_chat_and_keeps_the_start(
    tmp_path: Path,
) -> None:
    example = json.loads(EXAMPLE.read_text())
    # The example's prompt is a one-line placeholder that a real model follows loosely.
    compactor = {
        **example["agents"]["simple_agent"]["compactor"],
        "model": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "keep_recent_turns": 1,
    }
    data = example_config(compactor=compactor)
    data["models"]["small"]["context_window"] = 80
    data["agents"]["assistant"]["entrypoint"] = SINGLE
    session = await open_config_session(tmp_path, data)

    await session.run_turn("My name is Ada and my lucky number is 42. Reply with: ok.")
    for word in ("one", "two", "three", "four", "five"):
        await session.run_turn(f"Reply with the single word: {word}.")
    turn = await session.run_turn("What is my lucky number? Answer with the number only.")

    assert turn.response_messages
    history = (await session._stored_session.get_conversation()).context
    assert history[0].text.startswith("<conversation_summary>\n")
    assert len(history) < 14
    assert "42" in turn.response_messages[-1].text


# --- limits from the file ---


async def test_a_blank_message_is_refused_before_any_call(tmp_path: Path) -> None:
    session = await open_config_session(tmp_path, example_config())

    with pytest.raises(Exception, match="Cannot send message: it is empty"):
        await session.run_turn("  \n")

    assert (await session.get_spend()).input_tokens == 0


# --- bad runtime conditions with a good config ---


async def test_a_wrong_api_key_fails_the_turn_stores_nothing_and_does_not_leak_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    session = await open_config_session(tmp_path, example_config())

    with pytest.raises(TurnFailedError, match="AuthenticationError") as caught:
        await session.run_turn("Say hi.")

    assert SECRET not in str(caught.value)
    assert await session.get_messages() == []
    assert (await session.get_spend()).input_tokens == 0
    assert (await session._stored_session.get_conversation()).turns == []


async def test_a_model_that_does_not_exist_fails_the_turn_with_a_clear_error(
    tmp_path: Path,
) -> None:
    data = example_config()
    data["models"]["small"]["litellm_id"] = "openai/gpt-does-not-exist"
    session = await open_config_session(tmp_path, data)

    with pytest.raises(TurnFailedError, match="NotFoundError"):
        await session.run_turn("Say hi.")

    assert await session.get_messages() == []


async def test_an_unreachable_server_fails_fast_after_one_retry(tmp_path: Path) -> None:
    data = example_config()
    data["models"]["small"]["litellm_params"] = {
        "api_base": "http://127.0.0.1:9",
        "timeout": 2,
        "num_retries": 1,
    }
    session = await open_config_session(tmp_path, data)

    with pytest.raises(TurnFailedError, match="InternalServerError"):
        await session.run_turn("Say hi.")

    assert await session.get_messages() == []


async def test_a_session_recovers_after_a_failed_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await open_config_session(tmp_path, example_config())
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    with pytest.raises(TurnFailedError):
        await session.run_turn("Say hi.")
    monkeypatch.undo()  # The real key is back; the test never holds it.

    turn = await session.run_turn("Reply with the single word: pong.")

    assert turn.response_messages
    assert len(await session.get_messages()) == 2


async def test_a_summarizer_that_cannot_answer_fails_the_turn_with_a_labelled_error(
    tmp_path: Path,
) -> None:
    compactor = {
        "type": "summarize",
        "model": "broken",
        "instructions": SUMMARY_INSTRUCTIONS,
        "threshold": 0.5,
        "keep_recent_turns": 1,
    }
    data = example_config(compactor=compactor)
    data["models"]["broken"] = {
        "litellm_id": "openai/gpt-does-not-exist",
        "litellm_params": {"timeout": 30, "num_retries": 0},
    }
    data["models"]["small"]["context_window"] = 40
    data["agents"]["assistant"]["entrypoint"] = SINGLE
    session = await open_config_session(tmp_path, data)
    await session.run_turn("Reply with the single word: one.")
    await session.run_turn("Reply with the single word: two.")
    before = await session.get_messages()

    with pytest.raises(TurnFailedError, match=r"CompactorFailedError: Cannot compact conversation"):
        await session.run_turn("Reply with the single word: three.")

    assert await session.get_messages() == before


# --- bad configs: the file is refused at load or startup, naming the problem ---


def bad(**changes: Any) -> dict[str, Any]:
    return example_config(**changes)


def without(key: str) -> dict[str, Any]:
    data = example_config()
    del data[key]
    return data


def tool_with(**fields: Any) -> dict[str, Any]:
    data = example_config()
    data["tools"]["current_time"].update(fields)
    return data


def agent_with(**fields: Any) -> dict[str, Any]:
    data = example_config()
    data["agents"]["assistant"].update(fields)
    return data


BAD_CONFIGS = [
    ("no session_store", without("session_store"), "session_store"),
    ("no models", without("models"), "models"),
    ("unknown key", bad(max_tokens=5), "max_tokens"),
    ("agent unknown model", agent_with(model="nope"), "nope"),
    ("agent unknown tool", agent_with(tools=["nope"]), "nope"),
    ("agent unknown type", agent_with(type="nope"), "nope"),
    ("agent bad entrypoint", agent_with(entrypoint="nothing_here:build"), "nothing_here"),
    ("call limit zero", agent_with(max_model_calls=0), "max_model_calls"),
    ("call limit text", agent_with(max_model_calls=SECRET), "max_model_calls"),
    ("call limit true", agent_with(max_model_calls=True), "max_model_calls"),
    ("tool cap zero", tool_with(max_result_chars=0), "max_result_chars"),
    ("tool cap text", tool_with(max_result_chars=SECRET), "max_result_chars"),
    ("tool cap float", tool_with(max_result_chars=2.5), "max_result_chars"),
    ("the old global tool cap is gone", bad(max_tool_result_chars=100), "max_tool_result_chars"),
    (
        "tool timeout zero",
        bad(
            tools={
                "current_time": {
                    "type": "python",
                    "function": "examples.quick_start.tools:current_time",
                    "timeout": 0,
                }
            }
        ),
        "timeout",
    ),
    (
        "tool bad path",
        bad(
            tools={
                "current_time": {"type": "python", "function": "examples.quick_start.tools:nothing"}
            }
        ),
        "nothing",
    ),
    (
        "compaction unknown model",
        bad(
            compactor={
                "type": "summarize",
                "model": "nope",
                "instructions": "x",
                "threshold": 0.5,
                "keep_recent_turns": 1,
            }
        ),
        "nope",
    ),
    (
        "compaction threshold above one",
        bad(
            compactor={
                "type": "summarize",
                "model": "small",
                "instructions": "x",
                "threshold": 1.5,
                "keep_recent_turns": 1,
            }
        ),
        "threshold",
    ),
    (
        "compaction without instructions",
        bad(
            compactor={
                "type": "summarize",
                "model": "small",
                "threshold": 0.5,
                "keep_recent_turns": 1,
            }
        ),
        "instructions",
    ),
    (
        "model without id",
        bad(models={"small": {"litellm_params": {}}}),
        "litellm_id",
    ),
]


@pytest.mark.parametrize(("name", "data", "mentions"), BAD_CONFIGS, ids=[b[0] for b in BAD_CONFIGS])
def test_a_bad_config_is_refused_before_any_call_and_never_echoes_a_value(
    tmp_path: Path, name: str, data: dict[str, Any], mentions: str
) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ConfigError) as caught:
        build_harness(load_config(path))

    assert mentions in str(caught.value)
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("content", ["", "{", "[]", "null", '{"models": 1}'])
def test_a_file_that_is_not_a_config_is_refused(tmp_path: Path, content: str) -> None:
    path = tmp_path / "config.json"
    path.write_text(content)

    with pytest.raises(ConfigError):
        load_config(path)


def test_a_missing_config_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.json")
