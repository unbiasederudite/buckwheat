"""Real calls through config files, good and bad; opt-in with `make live`."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from buckwheat.bootstrap import build_session_manager
from buckwheat.config import load_config
from buckwheat.exceptions import ConfigError, TurnFailedError
from buckwheat.turn import Turn
from e2e_support import SINGLE
from fakes import SUMMARY_INSTRUCTIONS
from live_support import LIVE, example_config, open_config_session, tool_calls

pytestmark = LIVE

EXAMPLE = Path(__file__).parent.parent / "examples" / "quick_start" / "config.json"
SECRET = "sk-secret-123"  # noqa: S105


def tool_names_called(turn: Turn) -> list[str]:
    return [call.tool_name for call in tool_calls(turn)]


# --- good configs ---


async def test_the_shipped_example_config_runs_a_real_tool_turn_and_remembers_it(
    tmp_path: Path,
) -> None:
    session = await build_session_manager(load_config(EXAMPLE)).create_session("simple_agent")

    first = await session.send_turn("Use the current_time tool for UTC. Reply with only the year.")
    second = await session.send_turn("What did I just ask you for? Answer in five words.")

    assert "current_time" in tool_names_called(first)
    assert first.error_message is None
    assert str(datetime.now(UTC).year) in first.response_messages[-1].text
    assert first.usage.input_tokens > 0
    assert first.cost.usd is not None
    assert second.error_message is None
    assert len(await session.history()) == 2 + len(first.response_messages) + len(
        second.response_messages
    )
    assert (await session.usage()) == first.usage + second.usage


async def test_a_turn_can_pick_another_model_and_no_tools_and_spend_is_kept_per_model(
    tmp_path: Path,
) -> None:
    session = await open_config_session(tmp_path, example_config())

    on_small = await session.send_turn("Say hi.")
    on_large = await session.send_turn(
        "Use the current_time tool if you can, otherwise say 'no tool'.",
        requested_model_name="large",
        offered_tool_names=[],
    )

    assert list(on_small.spend) != list(on_large.spend)
    assert "gpt-4o-mini" in next(iter(on_small.spend))
    assert "gpt-4o" in next(iter(on_large.spend))
    assert on_large.requested_model_id == "openai/gpt-4o"
    assert tool_names_called(on_large) == []
    assert on_large.offered_tool_names == []


async def test_the_example_compaction_block_summarizes_a_long_chat_and_keeps_the_start(
    tmp_path: Path,
) -> None:
    example = json.loads(EXAMPLE.read_text())
    # The example's prompt is a one-line placeholder that a real model follows loosely.
    compaction = {
        **example["compaction"],
        "model_name": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "keep_recent_turns": 1,
    }
    data = example_config(compaction=compaction)
    data["models"]["small"]["context_window"] = 80
    data["agents"]["assistant"]["entrypoint"] = SINGLE
    session = await open_config_session(tmp_path, data)

    await session.send_turn("My name is Ada and my lucky number is 42. Reply with: ok.")
    for word in ("one", "two", "three", "four", "five"):
        await session.send_turn(f"Reply with the single word: {word}.")
    turn = await session.send_turn("What is my lucky number? Answer with the number only.")

    assert turn.error_message is None
    history = await session.history()
    assert history[0].text.startswith("<conversation_summary>\n")
    assert len(history) < 14
    assert "42" in turn.response_messages[-1].text


# --- limits from the file ---


async def test_a_message_over_the_file_cap_is_refused_before_any_call(tmp_path: Path) -> None:
    session = await open_config_session(tmp_path, example_config(max_user_message_chars=10))

    with pytest.raises(Exception, match="Cannot send message: 11 characters, the limit is 10"):
        await session.send_turn("x" * 11)

    assert (await session.usage()).input_tokens == 0


async def test_a_blank_message_is_refused_before_any_call(tmp_path: Path) -> None:
    session = await open_config_session(tmp_path, example_config())

    with pytest.raises(Exception, match="Cannot send message: it is empty"):
        await session.send_turn("  \n")

    assert (await session.usage()).input_tokens == 0


# --- bad runtime conditions with a good config ---


async def test_a_wrong_api_key_fails_the_turn_stores_nothing_and_does_not_leak_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    session = await open_config_session(tmp_path, example_config())

    with pytest.raises(TurnFailedError, match="AuthenticationError") as caught:
        await session.send_turn("Say hi.")

    assert SECRET not in str(caught.value)
    assert await session.history() == []
    assert (await session.usage()).input_tokens == 0
    [failed] = await session._memory.list_turns(session.session_id)
    assert failed.error_message is not None
    assert SECRET not in failed.error_message


async def test_a_model_that_does_not_exist_fails_the_turn_with_a_clear_error(
    tmp_path: Path,
) -> None:
    data = example_config()
    data["models"]["small"]["litellm_model_id"] = "openai/gpt-does-not-exist"
    session = await open_config_session(tmp_path, data)

    with pytest.raises(TurnFailedError, match="NotFoundError"):
        await session.send_turn("Say hi.")

    assert await session.history() == []


async def test_an_unreachable_server_fails_fast_after_one_retry(tmp_path: Path) -> None:
    data = example_config()
    data["models"]["small"]["litellm_params"] = {
        "api_base": "http://127.0.0.1:9",
        "timeout": 2,
        "num_retries": 1,
    }
    session = await open_config_session(tmp_path, data)

    with pytest.raises(TurnFailedError, match="InternalServerError"):
        await session.send_turn("Say hi.")

    assert await session.history() == []


async def test_a_session_recovers_after_a_failed_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await open_config_session(tmp_path, example_config())
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    with pytest.raises(TurnFailedError):
        await session.send_turn("Say hi.")
    monkeypatch.undo()  # The real key is back; the test never holds it.

    turn = await session.send_turn("Reply with the single word: pong.")

    assert turn.error_message is None
    assert len(await session.history()) == 2


async def test_a_summarizer_that_cannot_answer_fails_the_turn_with_a_labelled_error(
    tmp_path: Path,
) -> None:
    compaction = {
        "type": "summarize",
        "model_name": "broken",
        "instructions": SUMMARY_INSTRUCTIONS,
        "threshold": 0.5,
        "keep_recent_turns": 1,
    }
    data = example_config(compaction=compaction)
    data["models"]["broken"] = {
        "litellm_model_id": "openai/gpt-does-not-exist",
        "litellm_params": {"timeout": 30, "num_retries": 0},
    }
    data["models"]["small"]["context_window"] = 40
    data["agents"]["assistant"]["entrypoint"] = SINGLE
    session = await open_config_session(tmp_path, data)
    await session.send_turn("Reply with the single word: one.")
    await session.send_turn("Reply with the single word: two.")
    before = await session.history()

    with pytest.raises(TurnFailedError, match=r"CompactionFailedError: Cannot compact history"):
        await session.send_turn("Reply with the single word: three.")

    assert await session.history() == before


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
    ("no memory", without("memory"), "memory"),
    ("no models", without("models"), "models"),
    ("unknown key", bad(max_tokens=5), "max_tokens"),
    ("agent unknown model", agent_with(model_name="nope"), "nope"),
    ("agent unknown tool", agent_with(tool_names=["nope"]), "nope"),
    ("agent unknown type", agent_with(type="nope"), "nope"),
    ("agent bad entrypoint", agent_with(entrypoint="nothing_here:build"), "nothing_here"),
    ("call limit zero", agent_with(max_model_calls=0), "max_model_calls"),
    ("call limit text", agent_with(max_model_calls=SECRET), "max_model_calls"),
    ("call limit true", agent_with(max_model_calls=True), "max_model_calls"),
    ("tool cap zero", tool_with(max_result_chars=0), "max_result_chars"),
    ("tool cap text", tool_with(max_result_chars=SECRET), "max_result_chars"),
    ("tool cap float", tool_with(max_result_chars=2.5), "max_result_chars"),
    ("message cap text", bad(max_user_message_chars=SECRET), "max_user_message_chars"),
    ("the old global tool cap is gone", bad(max_tool_result_chars=100), "max_tool_result_chars"),
    (
        "tool timeout zero",
        bad(
            tools={
                "current_time": {
                    "type": "python",
                    "path": "examples.quick_start.tools:current_time",
                    "timeout": 0,
                }
            }
        ),
        "timeout",
    ),
    (
        "tool bad path",
        bad(
            tools={"current_time": {"type": "python", "path": "examples.quick_start.tools:nothing"}}
        ),
        "nothing",
    ),
    (
        "compaction unknown model",
        bad(
            compaction={
                "type": "summarize",
                "model_name": "nope",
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
            compaction={
                "type": "summarize",
                "model_name": "small",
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
            compaction={
                "type": "summarize",
                "model_name": "small",
                "threshold": 0.5,
                "keep_recent_turns": 1,
            }
        ),
        "instructions",
    ),
    (
        "model without id",
        bad(models={"small": {"litellm_params": {}}}),
        "litellm_model_id",
    ),
]


@pytest.mark.parametrize(("name", "data", "mentions"), BAD_CONFIGS, ids=[b[0] for b in BAD_CONFIGS])
def test_a_bad_config_is_refused_before_any_call_and_never_echoes_a_value(
    tmp_path: Path, name: str, data: dict[str, Any], mentions: str
) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ConfigError) as caught:
        build_session_manager(load_config(path))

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
