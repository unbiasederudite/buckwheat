"""End to end: provider failures, bad replies, concurrency and the shipped example config."""

import asyncio
import copy
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from buckwheat.exceptions import NotAllowedError, SessionBusyError, TurnFailedError
from buckwheat.messages import ToolResultPart
from e2e_support import harness_from_config, make_config, open_session, tool_agent, wait_until
from scripted_provider import Reply, ScriptedProvider, error_reply, text_reply, tool_reply

Scripted = Callable[..., ScriptedProvider]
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
        await session.send_turn("first")
    recovered = await session.send_turn("second")

    assert recovered.response_messages[0].text == "recovered"
    [failed, ok] = await session._memory.list_turns(session.session_id)
    assert failed.error_message is not None
    assert error_type in failed.error_message
    assert (failed.response_messages, failed.spend) == ([], {})
    assert ok.error_message is None
    assert [m["content"] for m in provider.requests[1]["messages"]] == [
        "Answer briefly.",
        "second",
    ]
    assert await session.history() == [ok.user_message, *ok.response_messages]


async def test_a_slow_provider_fails_the_turn_with_a_timeout_and_the_session_goes_on(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("too late", delay=1.5), text_reply("on time"))
    session = await open_session(tmp_path, provider, "plain", params={"timeout": 0.4})

    with pytest.raises(TurnFailedError, match="Timeout"):
        await session.send_turn("slow")
    turn = await session.send_turn("fast")

    assert turn.response_messages[0].text == "on time"


async def test_litellm_retries_a_failing_call_by_itself_and_only_the_good_attempt_is_counted(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(error_reply(500), text_reply("ok", prompt_tokens=11, completion_tokens=2))
    session = await open_session(tmp_path, provider, "plain", params={"num_retries": 2})

    turn = await session.send_turn("hi")

    assert len(provider.requests) == 2
    [spend] = turn.spend.values()
    assert (spend.usage.input_tokens, spend.usage.output_tokens) == (11, 2)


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
        await session.send_turn("first")
    await session.send_turn("second")

    [failed, _ok] = await session._memory.list_turns(session.session_id)
    assert failed.response_messages == []
    if problem != "IndexError":
        [spend] = failed.spend.values()
        assert spend.usage.input_tokens == 7
        assert spend.cost.usd is not None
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
        await session.send_turn("add")
    await session.send_turn("again")

    [failed, _ok] = await session._memory.list_turns(session.session_id)
    [spend] = failed.spend.values()
    assert (spend.usage.input_tokens, spend.usage.output_tokens) == (40, 9)
    assert failed.response_messages == []
    assert (await session.usage()).input_tokens == 40 + 7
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

    await session.send_turn("a")
    with pytest.raises(TurnFailedError):
        await session.send_turn("b")
    await session.send_turn("c")

    usage = await session.usage()
    assert (usage.input_tokens, usage.output_tokens) == (60, 6)
    cost = await session.cost()
    assert cost.usd is not None
    assert cost.usd > 0
    assert [m.text for m in await session.history()] == ["a", "one", "c", "three"]


async def test_a_turn_with_an_unknown_model_is_refused_before_any_request(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("never sent"))
    session = await open_session(tmp_path, provider)

    with pytest.raises(NotAllowedError, match="Unknown model 'huge'"):
        await session.send_turn("hi", requested_model_name="huge")

    assert provider.requests == []


async def test_a_second_turn_on_a_busy_session_is_refused_while_the_first_finishes(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("first answer", delay=0.4))
    session = await open_session(tmp_path, provider, "plain")

    first = asyncio.create_task(session.send_turn("first"))
    await wait_until(lambda: len(provider.requests) == 1)  # its reply is still on the way
    with pytest.raises(SessionBusyError):
        await session.send_turn("second")
    turn = await first

    assert turn.response_messages[0].text == "first answer"
    assert len(provider.requests) == 1
    assert len(await session._memory.list_turns(session.session_id)) == 1


async def test_two_sessions_run_turns_at_the_same_time_with_their_own_histories_and_spend(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("answer", delay=0.2, prompt_tokens=10, completion_tokens=1),
        text_reply("answer", delay=0.2, prompt_tokens=20, completion_tokens=2),
    )
    harness = harness_from_config(tmp_path, make_config(provider))
    first = await harness.create_session("plain")
    second = await harness.create_session("plain")

    turns = await asyncio.gather(first.send_turn("from first"), second.send_turn("from second"))

    assert sorted(t.usage.input_tokens for t in turns) == [10, 20]
    assert (await first.usage()).input_tokens + (await second.usage()).input_tokens == 30
    assert [m.text for m in await first.history()] == ["from first", "answer"]
    assert [m.text for m in await second.history()] == ["from second", "answer"]


async def test_a_cancelled_turn_is_stored_as_failed_and_frees_the_session(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("never read", delay=0.6), text_reply("after"))
    session = await open_session(tmp_path, provider, "plain")

    task = asyncio.create_task(session.send_turn("cancel me"))
    await wait_until(lambda: len(provider.requests) == 1)  # its reply is still on the way
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    turn = await session.send_turn("next")

    assert turn.response_messages[0].text == "after"
    [cancelled, done] = await session._memory.list_turns(session.session_id)
    assert (cancelled.error_message, cancelled.spend) == (
        "CancelledError",
        {},
    )  # in flight: not billed
    assert done.error_message is None
    assert [m.text for m in await session.history()] == ["next", "after"]


async def test_a_cancelled_turn_keeps_the_tokens_of_the_calls_that_finished(
    tmp_path: Path, scripted: Scripted
) -> None:
    call = ("call_1", "add", '{"a": 2, "b": 3}')
    provider = scripted(
        tool_reply(call, prompt_tokens=11, completion_tokens=4),
        text_reply("never read", delay=0.6),
    )
    session = await open_session(tmp_path, provider, agents={"assistant": tool_agent(["add"])})
    task = asyncio.create_task(session.send_turn("Add 2 and 3"))
    await wait_until(lambda: len(provider.requests) == 2)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [stored] = await session._memory.list_turns(session.session_id)
    assert stored.error_message == "CancelledError"
    assert (stored.usage.input_tokens, stored.usage.output_tokens) == (11, 4)
    assert await session.history() == []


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
            "model_name": "small",
            "entrypoint": "sample_graphs:build_parallel_sync",
        }
    }
    session = await open_session(tmp_path, provider, "parallel", agents=agents)

    turn = await session.send_turn("hi")

    assert len(provider.requests) == 2
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (30, 3)
    assert turn.response_messages[0].text in {"left", "right"}


async def test_a_turn_can_use_another_configured_model_and_records_the_one_that_answered(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("small answer", model="gpt-4o-mini-2024-07-18"),
        text_reply("large answer", model="gpt-4o-2024-08-06"),
    )
    session = await open_session(tmp_path, provider, "plain")

    small = await session.send_turn("one")
    large = await session.send_turn("two", requested_model_name="large")

    assert [r["model"] for r in provider.requests] == ["gpt-4o-mini", "gpt-4o"]
    assert (small.requested_model_id, list(small.spend)) == (
        "openai/gpt-4o-mini",
        ["gpt-4o-mini-2024-07-18"],
    )
    assert (large.requested_model_id, list(large.spend)) == (
        "openai/gpt-4o",
        ["gpt-4o-2024-08-06"],
    )
    assert large.cost.usd is not None
    assert small.cost.usd is not None
    assert large.cost.usd > small.cost.usd


async def test_each_session_keeps_the_agent_it_was_created_with(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("plain answer"), text_reply("tool answer"))
    harness = harness_from_config(tmp_path, make_config(provider))
    plain = await harness.create_session("plain")
    assistant = await harness.create_session("assistant")

    await plain.send_turn("hi")
    await assistant.send_turn("hi")

    assert "tools" not in provider.requests[0]
    assert "tools" in provider.requests[1]
    assert (await harness.get_session(plain.session_id)).session_id == plain.session_id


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
    session = await harness_from_config(tmp_path, config).create_session("simple_agent")

    turn = await session.send_turn("What time is it in Kyiv?")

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

    first = await session.send_turn("Run it")
    second = await session.send_turn("Are you ok?")

    result = first.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.is_error
    assert second.response_messages[0].text == "Still here."
    assert second.error_message is None
