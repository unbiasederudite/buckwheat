"""Edge cases of the model side, through the real LiteLLM and a scripted provider."""

from collections.abc import Callable
from pathlib import Path

import pytest

from buckwheat.exceptions import TurnFailedError
from e2e_support import open_session, tool_agent
from scripted_provider import ScriptedProvider, error_reply, text_reply, tool_reply

Scripted = Callable[..., ScriptedProvider]
ADD_2_3 = ("call_1", "add", '{"a": 2, "b": 3}')


@pytest.mark.parametrize(
    "finish", ["stop", "tool_calls", "function_call", "weird_new_reason", None]
)
async def test_a_finished_or_unknown_finish_reason_is_accepted(
    tmp_path: Path, scripted: Scripted, finish: str | None
) -> None:
    provider = scripted(text_reply("fine", finish=finish))  # type: ignore[arg-type]
    session = await open_session(tmp_path, provider, "plain")

    turn = await session.run_turn("hi")

    assert turn.response_messages[0].text == "fine"


@pytest.mark.parametrize(
    ("finish", "problem"),
    [("length", "cut off by the token limit"), ("content_filter", "withheld by the provider")],
)
async def test_an_unfinished_reply_fails_keeps_its_spend_and_leaves_the_session_usable(
    tmp_path: Path, scripted: Scripted, finish: str, problem: str
) -> None:
    provider = scripted(
        text_reply("half", finish=finish, prompt_tokens=11, completion_tokens=5),
        text_reply("fine", prompt_tokens=20, completion_tokens=6),
    )
    session = await open_session(tmp_path, provider, "plain")

    with pytest.raises(TurnFailedError, match=f"Cannot read reply: {problem}"):
        await session.run_turn("first")
    assert await session.messages() == []
    assert (await session._stored_session.get_conversation()).context_size is None
    second = await session.run_turn("second")

    [failed, ok] = (await session._stored_session.get_conversation()).turns
    assert failed.response_messages == []
    assert (failed.spend.input_tokens, failed.spend.output_tokens) == (11, 5)
    assert second.response_messages[0].text == "fine"
    assert ok.response_messages
    assert await session.spend() == failed.spend + ok.spend
    assert (await session._stored_session.get_conversation()).context_size == 26
    assert [m["role"] for m in provider.requests[1]["messages"]] == ["system", "user"]


async def test_a_tool_call_in_a_reply_that_says_stop_still_runs(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(tool_reply(ADD_2_3, finish="stop"), text_reply("The sum is 5."))
    session = await open_session(tmp_path, provider, agents={"assistant": tool_agent(["add"])})

    turn = await session.run_turn("Add 2 and 3")

    assert [m.role for m in turn.response_messages] == ["assistant", "tool", "assistant"]


async def test_a_complete_tool_call_in_a_cut_off_reply_does_not_run(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(tool_reply(ADD_2_3, finish="length"), text_reply("never reached"))
    session = await open_session(tmp_path, provider, agents={"assistant": tool_agent(["add"])})

    with pytest.raises(TurnFailedError, match="cut off by the token limit"):
        await session.run_turn("Add 2 and 3")

    assert len(provider.requests) == 1


async def test_a_slow_provider_fails_the_turn_without_spend_and_the_next_turn_works(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("too late", delay=1.0), text_reply("on time"))
    session = await open_session(tmp_path, provider, "plain", params={"timeout": 0.3})

    with pytest.raises(TurnFailedError, match="Timeout"):
        await session.run_turn("slow")
    turn = await session.run_turn("fast")

    [stored] = (await session._stored_session.get_conversation()).turns  # the slow one is not kept
    assert stored.id == turn.id
    assert turn.response_messages[0].text == "on time"
    assert await session.spend() == turn.spend


async def test_a_retry_after_a_timeout_counts_only_the_reply_that_arrived(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("too late", delay=1.0, prompt_tokens=99, completion_tokens=99),
        text_reply("on time", prompt_tokens=8, completion_tokens=2),
    )
    session = await open_session(
        tmp_path, provider, "plain", params={"timeout": 0.3, "num_retries": 1}
    )

    turn = await session.run_turn("hi")

    assert len(provider.requests) == 2
    assert (turn.spend.input_tokens, turn.spend.output_tokens) == (8, 2)


async def test_retries_by_the_provider_layer_do_not_use_up_the_agents_model_calls(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(error_reply(429, "rate limited"), text_reply("fine"))
    agents = {
        "plain": {
            "type": "langgraph",
            "instructions": "Answer briefly.",
            "model": "small",
            "entrypoint": "sample_graphs:build_single",
            "max_model_calls": 1,
        }
    }
    session = await open_session(
        tmp_path, provider, "plain", agents=agents, params={"num_retries": 1}
    )

    turn = await session.run_turn("hi")

    assert len(provider.requests) == 2
    assert turn.response_messages[0].text == "fine"


@pytest.mark.parametrize("retries", [0, 1, 2])
async def test_retries_that_run_out_fail_the_turn_after_a_bounded_number_of_attempts(
    tmp_path: Path, scripted: Scripted, retries: int
) -> None:
    provider = scripted(*[error_reply(500) for _ in range(20)])
    session = await open_session(tmp_path, provider, "plain", params={"num_retries": retries})

    with pytest.raises(TurnFailedError, match="InternalServerError"):
        await session.run_turn("hi")

    # LiteLLM's own retries and the OpenAI client's stack: up to 2 * retries + 1 requests are sent
    assert retries + 1 <= len(provider.requests) <= 2 * retries + 1


@pytest.mark.parametrize(("limit", "rounds_that_fit"), [(1, 0), (2, 1), (3, 2)])
async def test_the_call_limit_allows_exactly_that_many_calls_in_a_loop(
    tmp_path: Path, scripted: Scripted, limit: int, rounds_that_fit: int
) -> None:
    replies = [tool_reply((f"c{i}", "add", '{"a": 1, "b": 1}'), prompt_tokens=10) for i in range(5)]
    provider = scripted(*replies, text_reply("done"))
    agents = {"assistant": {**tool_agent(["add"]), "max_model_calls": limit}}
    session = await open_session(tmp_path, provider, agents=agents)

    with pytest.raises(
        TurnFailedError, match=rf"{limit} calls made in this Turn, the limit is {limit}"
    ):
        await session.run_turn("Loop")

    [failed] = (await session._stored_session.get_conversation()).turns
    assert len(provider.requests) == limit
    assert failed.spend.input_tokens == 10 * limit  # every call that was made is still paid for
    assert failed.response_messages == []
    assert await session.messages() == []
    assert rounds_that_fit == limit - 1
