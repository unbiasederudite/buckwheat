"""End to end: provider failures, bad replies, concurrency and the shipped example config."""

import asyncio
import copy
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from buckwheat.exceptions import SessionBusyError, TurnFailedError
from buckwheat.messages import ToolResultPart
from buckwheat.model import Model
from e2e_support import (
    build_from_file,
    make_config,
    open_session,
    session_from_config,
    tool_agent,
    wait_until,
)
from fakes import by_model, reopen_session, start_session
from scripted_provider import Reply, ScriptedProvider, error_reply, text_reply, tool_reply

Scripted = Callable[..., ScriptedProvider]


def large_model(provider: ScriptedProvider) -> Model:
    params = {"api_base": provider.url, "num_retries": 0, "timeout": 10}
    return Model(litellm_model_id="openai/gpt-4o", litellm_params=params)


EXAMPLE_CONFIG = json.loads(Path("examples/quick_start/config.json").read_text())


@pytest.mark.parametrize(
    ("reply", "error_type"),
    [
        (error_reply(500), "InternalServerError"),
        (error_reply(429), "RateLimitError"),
        (error_reply(401), "AuthenticationError"),
        (error_reply(400), "BadRequestError"),
        (Reply(raw=b"<html>not json</html>"), "InternalServerError"),
    ],
    ids=["server_error", "rate_limit", "bad_key", "bad_request", "html_body"],
)
async def test_a_provider_error_fails_the_turn_and_leaves_the_session_usable(
    tmp_path: Path, scripted: Scripted, reply: Reply, error_type: str
) -> None:
    provider = scripted(reply, text_reply("recovered"))
    session = await open_session(tmp_path, provider, "plain")

    with pytest.raises(TurnFailedError, match=error_type):
        await session.run_turn("first")
    recovered = await session.run_turn("second")

    assert recovered.response_messages[0].text == "recovered"
    [ok] = (await session._stored_session.get_conversation()).turns  # no model replied to "first"
    assert [m["content"] for m in provider.requests[1]["messages"]] == [
        "Answer briefly.",
        "second",
    ]
    assert await session.messages() == [ok.user_message, *ok.response_messages]


async def test_a_slow_provider_fails_the_turn_with_a_timeout_and_the_session_goes_on(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("too late", delay=1.5), text_reply("on time"))
    session = await open_session(tmp_path, provider, "plain", params={"timeout": 0.4})

    with pytest.raises(TurnFailedError, match="Timeout"):
        await session.run_turn("slow")
    turn = await session.run_turn("fast")

    assert turn.response_messages[0].text == "on time"


async def test_litellm_retries_a_failing_call_by_itself_and_only_the_good_attempt_is_counted(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(error_reply(500), text_reply("ok", prompt_tokens=11, completion_tokens=2))
    session = await open_session(tmp_path, provider, "plain", params={"num_retries": 2})

    turn = await session.run_turn("hi")

    assert len(provider.requests) == 2
    [spend] = by_model(turn).values()
    assert (spend.input_tokens, spend.output_tokens) == (11, 2)


@pytest.mark.parametrize(
    ("reply", "problem"),
    [
        (text_reply(None), "no text"),
        (text_reply(""), "no text"),
        (
            tool_reply(("c1", "add", '{"a": 2,')),
            "the arguments of a tool call are not a JSON object",
        ),
        (tool_reply(("c1", "add", "")), "the arguments of a tool call are not a JSON object"),
        (tool_reply(("c1", "add", "[1, 2]")), "the arguments of a tool call are not a JSON object"),
        (Reply(body={"id": "x", "object": "chat.completion", "choices": []}), "IndexError"),
        (text_reply(None, finish="length"), "cut off by the token limit"),
        (text_reply("half an answ", finish="length"), "cut off by the token limit"),
        (
            tool_reply(("c1", "add", '{"a": 2,'), finish="length"),
            "cut off by the token limit",
        ),
        (text_reply("sorry", finish="content_filter"), "withheld by the provider"),
    ],
    ids=[
        "null_content",
        "empty_content",
        "unreadable_arguments",
        "empty_arguments",
        "list_arguments",
        "no_choices",
        "cut_off_without_text",
        "cut_off_text",
        "cut_off_tool_call",
        "withheld",
    ],
)
async def test_an_unusable_reply_fails_the_turn_keeps_the_history_clean_and_keeps_what_it_cost(
    tmp_path: Path, scripted: Scripted, reply: Reply, problem: str
) -> None:
    provider = scripted(reply, text_reply("fine"))
    session = await open_session(tmp_path, provider)

    with pytest.raises(TurnFailedError, match=problem):
        await session.run_turn("first")
    await session.run_turn("second")

    [failed, _ok] = (await session._stored_session.get_conversation()).turns
    assert failed.response_messages == []
    if problem != "IndexError":
        [spend] = by_model(failed).values()
        assert spend.input_tokens == 7
        assert spend.cost_usd is not None
    assert [m["role"] for m in provider.requests[1]["messages"]] == ["system", "user"]


async def test_a_call_that_fails_after_a_tool_ran_still_counts_the_call_that_succeeded(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        tool_reply(("c1", "add", '{"a": 2, "b": 3}'), prompt_tokens=40, completion_tokens=9),
        error_reply(500),
        text_reply("recovered"),
    )
    session = await open_session(tmp_path, provider)

    with pytest.raises(TurnFailedError, match="InternalServerError"):
        await session.run_turn("add")
    await session.run_turn("again")

    [failed, _ok] = (await session._stored_session.get_conversation()).turns
    [spend] = by_model(failed).values()
    assert (spend.input_tokens, spend.output_tokens) == (40, 9)
    assert failed.response_messages == []
    assert (await session.spend()).input_tokens == 40 + 7
    assert [m["role"] for m in provider.requests[2]["messages"]] == ["system", "user"]


async def test_a_failed_turn_is_counted_in_the_session_totals_but_not_in_its_history(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("one", prompt_tokens=10, completion_tokens=1),
        text_reply(None, prompt_tokens=20, completion_tokens=2),
        text_reply("three", prompt_tokens=30, completion_tokens=3),
    )
    session = await open_session(tmp_path, provider, "plain")

    await session.run_turn("a")
    with pytest.raises(TurnFailedError):
        await session.run_turn("b")
    await session.run_turn("c")

    usage = await session.spend()
    assert (usage.input_tokens, usage.output_tokens) == (60, 6)
    cost = (await session.spend()).cost_usd
    assert cost is not None
    assert cost > 0
    assert [m.text for m in await session.messages()] == ["a", "one", "c", "three"]


async def test_a_second_turn_on_a_busy_session_is_refused_while_the_first_finishes(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("first answer", delay=0.4))
    session = await open_session(tmp_path, provider, "plain")

    first = asyncio.create_task(session.run_turn("first"))
    await wait_until(lambda: len(provider.requests) == 1)  # its reply is still on the way
    with pytest.raises(SessionBusyError):
        await session.run_turn("second")
    turn = await first

    assert turn.response_messages[0].text == "first answer"
    assert len(provider.requests) == 1
    assert len((await session._stored_session.get_conversation()).turns) == 1


async def test_two_sessions_run_turns_at_the_same_time_with_their_own_histories_and_spend(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("answer", delay=0.2, prompt_tokens=10, completion_tokens=1),
        text_reply("answer", delay=0.2, prompt_tokens=20, completion_tokens=2),
    )
    harness, loaded = build_from_file(tmp_path, make_config(provider))
    first = await start_session(harness, loaded.agents["plain"])
    second = await start_session(harness, loaded.agents["plain"])

    turns = await asyncio.gather(first.run_turn("from first"), second.run_turn("from second"))

    assert sorted(t.spend.input_tokens for t in turns) == [10, 20]
    assert (await first.spend()).input_tokens + (await second.spend()).input_tokens == 30
    assert [m.text for m in await first.messages()] == ["from first", "answer"]
    assert [m.text for m in await second.messages()] == ["from second", "answer"]


async def test_a_turn_cancelled_before_any_reply_is_not_stored_and_frees_the_session(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("never read", delay=0.6), text_reply("after"))
    session = await open_session(tmp_path, provider, "plain")

    task = asyncio.create_task(session.run_turn("cancel me"))
    await wait_until(lambda: len(provider.requests) == 1)  # its reply is still on the way
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    turn = await session.run_turn("next")

    assert turn.response_messages[0].text == "after"
    [done] = (await session._stored_session.get_conversation()).turns
    assert done.id == turn.id
    assert [m.text for m in await session.messages()] == ["next", "after"]


async def test_a_cancelled_turn_keeps_the_tokens_of_the_calls_that_finished(
    tmp_path: Path, scripted: Scripted
) -> None:
    call = ("call_1", "add", '{"a": 2, "b": 3}')
    provider = scripted(
        tool_reply(call, prompt_tokens=11, completion_tokens=4),
        text_reply("never read", delay=0.6),
    )
    session = await open_session(tmp_path, provider, agents={"assistant": tool_agent(["add"])})
    task = asyncio.create_task(session.run_turn("Add 2 and 3"))
    await wait_until(lambda: len(provider.requests) == 2)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [stored] = (await session._stored_session.get_conversation()).turns
    assert stored.response_messages == []
    assert (stored.spend.input_tokens, stored.spend.output_tokens) == (11, 4)
    assert await session.messages() == []


async def test_parallel_nodes_that_call_the_model_from_threads_are_all_counted(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("left", prompt_tokens=10, completion_tokens=1),
        text_reply("right", prompt_tokens=20, completion_tokens=2),
    )
    agents = {
        "parallel": {
            "type": "langgraph",
            "instructions": "Answer briefly.",
            "model": "small",
            "entrypoint": "sample_graphs:build_parallel_sync",
        }
    }
    session = await open_session(tmp_path, provider, "parallel", agents=agents)

    turn = await session.run_turn("hi")

    assert len(provider.requests) == 2
    assert (turn.spend.input_tokens, turn.spend.output_tokens) == (30, 3)
    assert turn.response_messages[0].text in {"left", "right"}


async def test_a_turn_can_use_another_configured_model_and_records_the_one_that_answered(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("small answer", model="gpt-4o-mini-2024-07-18"),
        text_reply("large answer", model="gpt-4o-2024-08-06"),
    )
    session = await open_session(tmp_path, provider, "plain")

    small = await session.run_turn("one")
    large = await session.run_turn("two", model=large_model(provider))

    assert [r["model"] for r in provider.requests] == ["gpt-4o-mini", "gpt-4o"]
    assert list(by_model(small)) == ["gpt-4o-mini-2024-07-18"]
    assert list(by_model(large)) == ["gpt-4o-2024-08-06"]
    assert large.spend.cost_usd is not None
    assert small.spend.cost_usd is not None
    assert large.spend.cost_usd > small.spend.cost_usd


async def test_each_session_keeps_the_agent_it_was_created_with(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("plain answer"), text_reply("tool answer"))
    harness, loaded = build_from_file(tmp_path, make_config(provider))
    plain = await start_session(harness, loaded.agents["plain"])
    assistant = await start_session(harness, loaded.agents["assistant"])

    await plain.run_turn("hi")
    await assistant.run_turn("hi")

    assert "tools" not in provider.requests[0]
    assert "tools" in provider.requests[1]
    assert (await reopen_session(harness, plain.id, loaded.agents["plain"])).id == plain.id


async def test_the_shipped_example_config_runs_its_tool_agent_end_to_end(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        tool_reply(("c1", "current_time", '{"timezone": "Europe/Kyiv"}')),
        text_reply("It is afternoon in Kyiv."),
    )
    config = copy.deepcopy(EXAMPLE_CONFIG)
    for model in config["models"].values():
        model["litellm_params"] = {"api_base": provider.url, "num_retries": 0, "timeout": 10}
    session = await session_from_config(tmp_path, config, "simple_agent")

    turn = await session.run_turn("What time is it in Kyiv?")

    result = turn.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert not result.is_error
    assert datetime.fromisoformat(result.text).utcoffset() is not None
    assert result.text.endswith(("+02:00", "+03:00"))
    assert turn.response_messages[-1].text == "It is afternoon in Kyiv."


async def test_a_tool_that_always_fails_does_not_stop_the_model_from_answering_next_turn(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        tool_reply(("c1", "fails", "{}")),
        text_reply("It failed."),
        text_reply("Still here."),
    )
    session = await open_session(tmp_path, provider, agents={"assistant": tool_agent(["fails"])})

    first = await session.run_turn("Run it")
    second = await session.run_turn("Are you ok?")

    result = first.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.is_error
    assert second.response_messages[0].text == "Still here."
    assert second.response_messages
