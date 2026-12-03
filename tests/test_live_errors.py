"""Real calls: every way a Turn can fail, with the exact texts the host, the Memory and the log get.

Each case checks the same four places: the raised error, the stored Turn, the `turn_finished`
event and what must not appear anywhere public. Opt-in with `make live`.
"""

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest

from buckwheat.exceptions import (
    NotAllowedError,
    SessionBusyError,
    SessionNotFoundError,
    TurnFailedError,
)
from buckwheat.session import Session
from e2e_support import SINGLE, build_manager, tool_agent
from fakes import cause_name
from live_support import LIVE, PARAMS, live_config, open_live_session, tool_results

pytestmark = [*LIVE, pytest.mark.usefixtures("record_debug_logs")]

SUMMARY = {
    "type": "summarize",
    "model_name": "bad_key",
    "instructions": "Summarize the conversation.",
    "threshold": 0.1,
    "keep_recent_turns": 1,
}


def logged_error(record: logging.LogRecord) -> str:
    assert record.exc_info is not None
    return logging.Formatter().formatException(record.exc_info)


def events(caplog: pytest.LogCaptureFixture, name: str) -> list[Any]:
    return [record for record in caplog.records if record.getMessage() == name]


def single(**fields: Any) -> dict[str, Any]:
    return {**tool_agent([], SINGLE, PARAMS), **fields}


async def stored(session: Session) -> list[Any]:
    return await session._memory.list_turns(session.session_id)


async def failed_turn(session: Session, text: str = "Say hi.", **arguments: Any) -> TurnFailedError:
    with pytest.raises(TurnFailedError) as caught:
        await session.send_turn(text, **arguments)
    return caught.value


def check_failed(
    caught: TurnFailedError, turns: list[Any], caplog: pytest.LogCaptureFixture, cause_type: str
) -> None:
    """The raised text, the stored text and the log all tell the same story."""
    text = str(caught)
    assert turns[-1].error_message == text  # the stored Turn holds what the host got
    wrapper = caught.__cause__
    assert type(wrapper).__name__ == "AgentFailedError"  # the host keeps the whole chain
    assert wrapper is not None
    assert type(wrapper.__cause__).__name__ == cause_type
    assert "Traceback" not in text
    [finished] = events(caplog, "turn_finished")
    assert finished.status == "failed"
    assert cause_name(finished) == cause_type
    written = logged_error(finished)  # only the log has the stack and the cause's text
    assert "AgentFailedError: Cannot run graph" in written
    assert f"{cause_type}: " in written


# Before the Turn: refused, nothing is called, nothing is stored.


async def test_a_refused_request_names_what_is_wrong_and_costs_nothing(tmp_path: Path) -> None:
    session = await open_live_session(tmp_path, limits={"max_user_message_chars": 5})
    cases: list[tuple[dict[str, Any], str]] = [
        ({"text": "  "}, "Cannot send message: it is empty"),
        ({"text": "123456"}, "Cannot send message: 6 characters, the limit is 5"),
        ({"text": "hi", "requested_model_name": "nope"}, "Unknown model 'nope'"),
        ({"text": "hi", "offered_tool_names": ["nope"]}, "Unknown tool 'nope'"),
    ]

    for arguments, text in cases:
        with pytest.raises(NotAllowedError) as caught:
            await session.send_turn(**arguments)
        assert str(caught.value) == text

    assert await stored(session) == []
    assert (await session.usage()).input_tokens == 0


async def test_an_unknown_agent_or_session_is_named(tmp_path: Path) -> None:
    manager = build_manager(tmp_path, live_config())

    with pytest.raises(NotAllowedError) as unknown_agent:
        await manager.create_session("nope")
    with pytest.raises(SessionNotFoundError) as unknown_session:
        await manager.get_session("nope")

    assert str(unknown_agent.value) == "Unknown agent 'nope'"
    assert str(unknown_session.value) == "Session 'nope' not found"
    assert unknown_session.value.__cause__ is None  # the KeyError is hidden on purpose


async def test_a_second_turn_at_the_same_time_is_refused_and_the_first_finishes(
    tmp_path: Path,
) -> None:
    session = await open_live_session(tmp_path, "plain")

    first = asyncio.create_task(session.send_turn("Reply with the single word: one."))
    await asyncio.sleep(0.05)
    with pytest.raises(SessionBusyError) as caught:
        await session.send_turn("Reply with the single word: two.")
    turn = await first

    assert str(caught.value) == f"Session {session.session_id!r} is busy"
    assert turn.error_message is None
    assert len(await stored(session)) == 1


# During the Turn: the Turn fails and is stored with the public text.


async def test_a_rejected_key_gives_the_host_and_the_store_only_its_class(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    session = await open_live_session(tmp_path, "plain")

    caught = await failed_turn(session, requested_model_name="bad_key")

    assert str(caught) == "AgentFailedError: Cannot run graph (Caused by AuthenticationError)"
    check_failed(caught, await stored(session), caplog, "AuthenticationError")
    assert "sk-not-a-real-key" not in str(caught)
    [failed] = events(caplog, "model_call_finished")
    assert (failed.status, cause_name(failed)) == ("failed", "AuthenticationError")
    assert "Incorrect API key" in logged_error(failed) or "401" in logged_error(failed)


async def test_a_reply_cut_off_by_the_token_limit_is_our_own_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cut = single(model_params={"temperature": 0, "max_tokens": 3})
    session = await open_live_session(tmp_path, agents={"assistant": cut})

    caught = await failed_turn(session, "Write a long paragraph about the sea.")

    assert str(caught) == (
        "AgentFailedError: Cannot run graph "
        "(Caused by ModelFailedError: Cannot read reply: cut off by the token limit)"
    )
    check_failed(caught, await stored(session), caplog, "ModelFailedError")


async def test_the_model_call_limit_is_our_own_error_and_the_call_made_is_paid_for(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    tight = tool_agent(["add"], model_params=PARAMS) | {"max_model_calls": 1}
    session = await open_live_session(tmp_path, agents={"assistant": tight})

    caught = await failed_turn(session, "Use the add tool to add 2 and 3, then tell me the sum.")

    assert str(caught) == (
        "AgentFailedError: Cannot run graph (Caused by ModelFailedError: "
        "Cannot call model: 1 calls made in this Turn, the limit is 1)"
    )
    check_failed(caught, await stored(session), caplog, "ModelFailedError")
    assert (await session.usage()).input_tokens > 0


async def test_a_provider_timeout_gives_only_its_class(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    session = await open_live_session(
        tmp_path,
        agents={"assistant": single()},
        model_fields={"litellm_params": {"timeout": 0.001, "num_retries": 0}},
    )

    caught = await failed_turn(session)

    assert str(caught) == "AgentFailedError: Cannot run graph (Caused by Timeout)"
    check_failed(caught, await stored(session), caplog, "Timeout")


async def test_a_failed_summary_labels_the_cause_by_its_class_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    session = await open_live_session(
        tmp_path, agents={"assistant": single()}, compaction=SUMMARY, context_window=60
    )

    caught = None
    for _ in range(4):  # the summary is asked for once the history has grown
        try:
            await session.send_turn("Reply with the single word: ok.")
        except TurnFailedError as error:
            caught = error
            break

    assert caught is not None
    expected = "CompactionFailedError: Cannot compact history (Caused by AuthenticationError)"
    assert str(caught) == expected
    wrapper = caught.__cause__
    assert type(wrapper).__name__ == "CompactionFailedError"
    assert wrapper is not None
    assert type(wrapper.__cause__).__name__ == "AuthenticationError"
    [failed] = events(caplog, "compaction_finished")
    assert (failed.status, cause_name(failed)) == ("failed", "AuthenticationError")
    assert "sk-not-a-real-key" not in str(caught)


async def test_a_cancelled_turn_is_stored_and_logged_as_cancelled(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    session = await open_live_session(tmp_path, "plain")

    task = asyncio.create_task(session.send_turn("Reply with the single word: slow."))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [turn] = await stored(session)
    assert turn.error_message == "CancelledError"
    [finished] = events(caplog, "turn_finished")
    assert (finished.status, cause_name(finished)) == ("cancelled", "CancelledError")
    assert logged_error(finished).startswith("Traceback")


# Inside a tool: the Turn goes on, the model gets the public text, the log gets the detail.


async def test_a_tool_that_raises_tells_the_model_only_the_class_and_the_log_the_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    agent = tool_agent(["leaks_secret"], model_params=PARAMS)
    session = await open_live_session(tmp_path, agents={"assistant": agent})

    turn = await session.send_turn("Call the leaks_secret tool once, then say done.")

    results = tool_results(turn)
    assert results
    assert {r.text for r in results} == {
        "ToolFailedError: Cannot run tool (Caused by RuntimeError)"
    }
    assert turn.error_message is None
    assert "hunter2" not in repr(await stored(session))
    failures = [r for r in events(caplog, "tool_call_finished") if r.status == "failed"]
    assert failures
    assert all(cause_name(r) == "RuntimeError" for r in failures)
    assert any("hunter2" in logged_error(r) for r in failures)  # log only


async def test_a_tool_that_times_out_says_so_to_the_model_and_the_turn_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    agent = tool_agent(["sleep_async"], model_params=PARAMS)
    session = await open_live_session(
        tmp_path, agents={"assistant": agent}, tool_fields={"sleep_async": {"timeout": 1}}
    )

    turn = await session.send_turn("Call sleep_async with seconds 5, then say done.")

    texts = {r.text for r in tool_results(turn)}
    assert texts == {"ToolFailedError: Cannot run tool: timed out after 1.0 seconds"}
    assert turn.error_message is None
    calls = events(caplog, "tool_call_finished")
    assert {r.status for r in calls} == {"failed"}
    assert all("timed out after 1.0 seconds" in logged_error(r) for r in calls)
