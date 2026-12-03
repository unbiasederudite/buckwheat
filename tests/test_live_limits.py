"""Real calls: the limits, the finish reasons and compaction together; opt-in with `make live`."""

from pathlib import Path
from typing import Any

import pytest

from buckwheat.exceptions import TurnFailedError
from buckwheat.session import Session
from e2e_support import SINGLE, TOOL_LOOP
from fakes import SUMMARY_INSTRUCTIONS
from live_support import LIVE, PARAMS, open_live_session, tool_results

pytestmark = LIVE


def agent(
    entrypoint: str = TOOL_LOOP, tools: list[str] | None = None, **fields: Any
) -> dict[str, Any]:
    return {
        "type": "langgraph",
        "instructions": "Follow the user's instructions exactly. Be brief.",
        "model_name": "small",
        "model_params": PARAMS,
        "tool_names": tools or [],
        "entrypoint": entrypoint,
        **fields,
    }


async def open_session_of(tmp_path: Path, agent_entry: dict[str, Any], **fields: Any) -> Session:
    return await open_live_session(tmp_path, agents={"assistant": agent_entry}, **fields)


async def test_a_real_reply_cut_off_by_max_tokens_fails_the_turn_and_costs_what_it_used(
    tmp_path: Path,
) -> None:
    short = agent(SINGLE, model_params={"temperature": 0, "max_tokens": 3})
    session = await open_session_of(tmp_path, short)

    with pytest.raises(TurnFailedError, match="Cannot read reply: cut off by the token limit"):
        await session.send_turn("Write a long paragraph about the sea.")

    [failed] = await session._memory.list_turns(session.session_id)
    [spend] = failed.spend.values()
    assert spend.usage.output_tokens == 3
    assert spend.cost.usd is not None
    assert await session.history() == []


async def test_a_real_provider_timeout_fails_the_turn_without_a_stored_message(
    tmp_path: Path,
) -> None:
    session = await open_session_of(
        tmp_path,
        agent(SINGLE),
        model_fields={"litellm_params": {"timeout": 0.001, "num_retries": 0}},
    )

    with pytest.raises(TurnFailedError, match="Timeout"):
        await session.send_turn("Say hello.")

    assert await session.history() == []
    assert (await session.usage()).input_tokens == 0


async def test_the_model_call_limit_stops_a_real_tool_loop_and_a_larger_one_lets_it_finish(
    tmp_path: Path,
) -> None:
    prompt = "Use the add tool to add 2 and 3, then tell me the sum."
    (tmp_path / "tight").mkdir()
    (tmp_path / "roomy").mkdir()
    tight = await open_session_of(tmp_path / "tight", agent(tools=["add"], max_model_calls=1))
    with pytest.raises(
        TurnFailedError, match="Cannot call model: 1 calls made in this Turn, the limit is 1"
    ):
        await tight.send_turn(prompt)
    [failed] = await tight._memory.list_turns(tight.session_id)
    assert failed.usage.input_tokens > 0  # the one call was paid for

    roomy = await open_session_of(tmp_path / "roomy", agent(tools=["add"], max_model_calls=2))
    turn = await roomy.send_turn(prompt)

    assert "5" in turn.response_messages[-1].text


async def test_a_real_model_is_told_that_a_tool_result_was_cut(tmp_path: Path) -> None:
    session = await open_session_of(
        tmp_path, agent(tools=["repeat"]), tool_fields={"repeat": {"max_result_chars": 20}}
    )

    turn = await session.send_turn(
        "Call the repeat tool with text 'ab' and times 100. Then say whether its result was "
        "truncated, answering only 'yes' or 'no'."
    )

    [first, *_] = tool_results(turn)  # a model may try again with a smaller request
    assert first.text == "ab" * 10 + "\n[truncated: showing 20 of 200 characters]"
    assert "yes" in turn.response_messages[-1].text.lower()


async def test_a_real_model_sees_a_tool_timeout_as_an_error_and_the_turn_finishes(
    tmp_path: Path,
) -> None:
    session = await open_session_of(
        tmp_path,
        agent(tools=["sleep_async"]),
        tool_fields={"sleep_async": {"timeout": 0.2}},
    )

    turn = await session.send_turn(
        "Call the sleep_async tool with seconds 5. Then say 'worked' if it returned a result "
        "or 'failed' if it returned an error. One word."
    )

    # A real model tries the failing tool several times before it gives up.
    outcomes = tool_results(turn)
    assert outcomes
    assert all(r.is_error for r in outcomes)
    assert {r.text for r in outcomes} == {
        "ToolFailedError: Cannot run tool: timed out after 0.2 seconds"
    }
    assert "failed" in turn.response_messages[-1].text.lower()


async def test_the_call_limit_stops_a_real_model_that_keeps_retrying_a_failing_tool(
    tmp_path: Path,
) -> None:
    session = await open_session_of(
        tmp_path,
        agent(tools=["sleep_async"], max_model_calls=3),
        tool_fields={"sleep_async": {"timeout": 0.1}},
    )

    with pytest.raises(
        TurnFailedError, match="Cannot call model: 3 calls made in this Turn, the limit is 3"
    ):
        await session.send_turn(
            "Call the sleep_async tool with seconds 5. If it fails, call it again. "
            "Keep trying until it returns a result; never give up."
        )

    [failed] = await session._memory.list_turns(session.session_id)
    assert failed.usage.input_tokens > 0
    assert await session.history() == []


async def test_a_summary_does_not_use_up_a_real_agents_single_call(tmp_path: Path) -> None:
    compaction = {
        "type": "summarize",
        "model_name": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "model_params": {"temperature": 0, "max_tokens": 200},
        "threshold": 0.5,
        "keep_recent_turns": 1,
    }
    session = await open_session_of(
        tmp_path,
        agent(SINGLE, max_model_calls=1),
        model_fields={"context_window": 120},
        compaction=compaction,
    )

    turns = [
        await session.send_turn(text)
        for text in ("My name is Ada.", "I like blue.", "I live in Kyiv.", "What is my name?")
    ]

    assert all(turn.error_message is None for turn in turns)
    [first, *_] = await session.history()
    assert first.text.startswith("<conversation_summary>\n")


async def test_a_message_over_the_cap_is_refused_before_any_call_is_made(tmp_path: Path) -> None:
    session = await open_session_of(tmp_path, agent(SINGLE), limits={"max_user_message_chars": 10})

    with pytest.raises(Exception, match="Cannot send message: 11 characters, the limit is 10"):
        await session.send_turn("x" * 11)

    assert (await session.usage()).input_tokens == 0
