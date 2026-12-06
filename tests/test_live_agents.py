"""Real calls to a model provider through whole Agents and Tools; opt-in with `make live`."""

import asyncio
import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from buckwheat.exceptions import TurnFailedError
from e2e_support import harness_from_config, tool_agent
from fakes import SUMMARY_INSTRUCTIONS
from live_support import (
    LIVE,
    PARAMS,
    live_config,
    open_live_session,
    tool_calls,
    tool_results,
)

pytestmark = LIVE

EXAMPLE_CONFIG = json.loads(Path("examples/quick_start/config.json").read_text())


def only_agent(tool_names: list[str]) -> dict[str, Any]:
    return {"assistant": tool_agent(tool_names, model_params=PARAMS)}


async def test_the_model_picks_the_right_tool_among_several(tmp_path: Path) -> None:
    session = await open_live_session(tmp_path)

    turn = await session.send_turn("Greet Ada using a tool.")

    assert [(call.tool_name, call.arguments) for call in tool_calls(turn)] == [
        ("greet", {"name": "Ada"})
    ]
    assert [result.text for result in tool_results(turn)] == ["Hello, Ada"]
    assert "Ada" in turn.response_messages[-1].text


async def test_dependent_tool_calls_run_in_sequence_within_one_turn(tmp_path: Path) -> None:
    session = await open_live_session(tmp_path)

    turn = await session.send_turn(
        "Use the add tool to add 2 and 3, then use the add tool again to add 10 to that "
        "result. Answer with just the number."
    )

    assert len(tool_calls(turn)) >= 2
    assert tool_calls(turn)[0].arguments == {"a": 2, "b": 3}
    assert {"5", "15"} <= {result.text for result in tool_results(turn)}
    assert "15" in turn.response_messages[-1].text


async def test_parallel_tool_calls_all_run_and_the_answer_uses_them(tmp_path: Path) -> None:
    session = await open_live_session(tmp_path)

    turn = await session.send_turn(
        "Use the add tool for 1+2 and for 3+4 in the same step. "
        "Reply with the two sums separated by a comma."
    )

    assert sorted(result.text for result in tool_results(turn)) == ["3", "7"]
    assert len(tool_calls(turn)) == 2
    final = turn.response_messages[-1].text
    assert "3" in final
    assert "7" in final


async def test_a_failing_tool_is_reported_to_the_model_without_leaking_its_message(
    tmp_path: Path,
) -> None:
    session = await open_live_session(tmp_path, agents=only_agent(["leaks_secret"]))

    turn = await session.send_turn("Call the leaks_secret tool, then say whether it worked.")

    assert turn.error_message is None
    [result] = tool_results(turn)
    assert result.is_error
    assert result.text == "ToolFailedError: Cannot run tool (Caused by RuntimeError)"
    assert "hunter2" not in turn.model_dump_json()
    assert turn.response_messages[-1].text.strip()


async def test_a_turn_that_offers_no_tools_gets_a_plain_answer(tmp_path: Path) -> None:
    session = await open_live_session(tmp_path)

    turn = await session.send_turn("What is 2 + 3?", offered_tool_names=[])

    assert tool_calls(turn) == []
    assert turn.offered_tool_names == []
    assert "5" in turn.response_messages[0].text


async def test_a_tool_exchange_is_remembered_by_the_next_turn(tmp_path: Path) -> None:
    session = await open_live_session(tmp_path)
    await session.send_turn("Use the add tool to add 2 and 3.")

    turn = await session.send_turn("What number did the tool return? Answer with the number only.")

    assert "5" in turn.response_messages[-1].text


async def test_the_spend_of_a_tool_loop_is_counted_and_adds_up_in_the_session(
    tmp_path: Path,
) -> None:
    session = await open_live_session(tmp_path)

    first = await session.send_turn("Use the add tool to add 2 and 3. Answer with the number.")
    second = await session.send_turn("Now greet Ada with the greet tool.")

    for turn in (first, second):
        [answered_model_id] = turn.spend
        assert answered_model_id.startswith("gpt-4o-mini")
        assert turn.usage.input_tokens > 0
        assert turn.usage.output_tokens > 0
        assert turn.cost.usd is not None
        assert turn.cost.usd > 0
    assert await session.usage() == first.usage + second.usage
    session_cost = await session.cost()
    assert session_cost.usd == pytest.approx((first.cost + second.cost).usd)
    assert second.usage.input_tokens > first.usage.input_tokens  # the history grew


async def test_a_turn_can_use_a_second_model_and_records_which_one_answered(
    tmp_path: Path,
) -> None:
    session = await open_live_session(tmp_path, "plain")

    small = await session.send_turn("Reply with the single word: ping.")
    large = await session.send_turn(
        "Reply with the single word: pong.", requested_model_name="large"
    )

    assert next(iter(small.spend)).startswith("gpt-4o-mini")
    [large_id] = large.spend
    assert large_id.startswith("gpt-4o")
    assert not large_id.startswith("gpt-4o-mini")
    assert (small.requested_model_id, large.requested_model_id) == (
        "openai/gpt-4o-mini",
        "openai/gpt-4o",
    )


async def test_parallel_threads_are_all_counted_against_one_call(tmp_path: Path) -> None:
    agents = {
        "single": {
            "type": "langgraph",
            "instructions": "Answer in one word.",
            "model_name": "small",
            "model_params": PARAMS,
            "entrypoint": "sample_graphs:build_single_sync",
        },
        "parallel": {
            "type": "langgraph",
            "instructions": "Answer in one word.",
            "model_name": "small",
            "model_params": PARAMS,
            "entrypoint": "sample_graphs:build_parallel_sync",
        },
    }
    harness = harness_from_config(tmp_path, live_config(agents=agents))
    single = await (await harness.create_session("single")).send_turn("Say hello.")
    parallel = await (await harness.create_session("parallel")).send_turn("Say hello.")

    assert parallel.usage.input_tokens == 2 * single.usage.input_tokens
    assert len(parallel.spend) == 1


async def test_a_cut_off_tool_call_fails_the_turn_but_keeps_what_it_cost(tmp_path: Path) -> None:
    capped = tool_agent(["greet"], model_params={**PARAMS, "max_tokens": 12})
    session = await open_live_session(tmp_path, agents={"assistant": capped})

    with pytest.raises(TurnFailedError, match="Cannot read reply: cut off by the token limit"):
        await session.send_turn("Use the greet tool for Ada.")

    [failed] = await session._memory.list_turns(session.session_id)
    assert failed.response_messages == []
    [spend] = failed.spend.values()
    assert spend.usage.input_tokens > 0
    assert spend.usage.output_tokens > 0
    assert spend.cost.usd is not None
    assert spend.cost.usd > 0
    assert await session.history() == []


async def test_a_reply_too_short_to_hold_anything_fails_the_turn(tmp_path: Path) -> None:
    capped = tool_agent(["greet"], model_params={**PARAMS, "max_tokens": 6})
    session = await open_live_session(tmp_path, agents={"assistant": capped})

    with pytest.raises(TurnFailedError, match="Cannot read reply"):
        await session.send_turn("Use the greet tool for Ada.")

    assert await session.history() == []
    assert (await session.usage()).input_tokens > 0


async def test_a_rejected_api_key_fails_the_turn_and_the_session_goes_on(tmp_path: Path) -> None:
    session = await open_live_session(tmp_path, "plain")

    with pytest.raises(TurnFailedError, match="AuthenticationError"):
        await session.send_turn("hi", requested_model_name="bad_key")
    turn = await session.send_turn("Reply with the single word: pong.")

    [failed, ok] = await session._memory.list_turns(session.session_id)
    assert failed.spend == {}
    assert ok.error_message is None
    assert turn.response_messages[0].text.strip()
    assert await session.history() == [turn.user_message, *turn.response_messages]


async def test_two_sessions_run_turns_at_the_same_time_with_separate_spend(tmp_path: Path) -> None:
    harness = harness_from_config(tmp_path, live_config())
    first = await harness.create_session("plain")
    second = await harness.create_session("plain")

    turns = await asyncio.gather(
        first.send_turn("Reply with the single word: alpha."),
        second.send_turn("Reply with the single word: beta."),
    )

    assert "alpha" in turns[0].response_messages[0].text.lower()
    assert "beta" in turns[1].response_messages[0].text.lower()
    assert (await first.usage()) == turns[0].usage
    assert (await second.usage()) == turns[1].usage


async def test_cancelling_a_turn_stores_it_as_failed_and_frees_the_session(
    tmp_path: Path,
) -> None:
    session = await open_live_session(tmp_path, "plain")

    task = asyncio.create_task(session.send_turn("Reply with the single word: slow."))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    turn = await session.send_turn("Reply with the single word: pong.")

    assert turn.response_messages[0].text.strip()
    [cancelled, done] = await session._memory.list_turns(session.session_id)
    assert cancelled.error_message == "CancelledError"
    assert done.error_message is None


async def test_non_ascii_text_goes_through_a_real_model_and_tool(tmp_path: Path) -> None:
    session = await open_live_session(tmp_path)

    turn = await session.send_turn("Greet Zoë using the greet tool.")

    [call] = tool_calls(turn)
    assert call.arguments["name"].startswith("Zo")
    [result] = tool_results(turn)
    assert result.text == f"Hello, {call.arguments['name']}"
    assert "Zo" in turn.response_messages[-1].text


async def test_the_shipped_example_config_runs_its_tool_agent_with_a_real_model(
    tmp_path: Path,
) -> None:
    harness = harness_from_config(tmp_path, copy.deepcopy(EXAMPLE_CONFIG))
    session = await harness.create_session("simple_agent")

    turn = await session.send_turn("What time is it in UTC right now? Use the tool.")

    [call] = tool_calls(turn)
    assert call.tool_name == "current_time"
    [result] = tool_results(turn)
    assert not result.is_error
    assert datetime.fromisoformat(result.text).utcoffset() is not None
    assert turn.response_messages[-1].text.strip()
    assert turn.cost.usd is not None
    assert turn.cost.usd > 0


async def test_a_long_conversation_is_summarized_and_the_model_still_knows_the_start(
    tmp_path: Path,
) -> None:
    compaction = {
        "type": "summarize",
        "model_name": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "model_params": {"temperature": 0},  # a steadier summary
        "threshold": 0.5,
        "keep_recent_turns": 1,
    }
    config = live_config(compaction=compaction, context_window=120)
    session = await harness_from_config(tmp_path, config).create_session("plain")

    await session.send_turn("My name is Ada and my favorite number is 42. Reply with: ok.")
    for word in ("one", "two", "three", "four"):
        await session.send_turn(f"Reply with the single word: {word}.")
    turn = await session.send_turn("What is my name? Answer with the name only.")

    assert turn.error_message is None
    assert "Ada" in turn.response_messages[-1].text
    [summary, *_] = await session._memory.list_turns(session.session_id)
    assert summary.user_message.text.startswith("<conversation_summary>\n")
    assert (await session.history())[0] == summary.user_message
    assert (await session.usage()).input_tokens > 0
