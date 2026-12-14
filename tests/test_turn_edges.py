"""Edge cases of a Turn: a Session that is gone, a store that fails, limits and logged fields."""

import asyncio
import logging

import pytest
from pydantic import ConfigDict, Field

from buckwheat.conversation import Conversation
from buckwheat.exceptions import SessionNotFoundError, TurnFailedError
from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRunner, Model
from buckwheat.model.spend import Spend
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.turn import Turn
from e2e_support import make_agent
from error_support import chain_text
from fakes import (
    FAKE_SPEND,
    HELPER,
    LARGE,
    SMALL,
    SUMMARY_SPEND,
    AgentSession,
    BlockingAgent,
    FailingAgent,
    FakeCompactor,
    ReturningAgent,
    by_model,
    fake_litellm,
    ledger_of,
    litellm_response,
    litellm_tool_call,
    logged,
    make_harness,
    make_session,
    python_tool,
    start_session,
    within,
)
from log_support import check_schema


class DeletingStore(InMemorySessionStore):
    """A store that loses the Session just before it saves a Turn."""

    async def add_turn(self, session_id: str, turn: Turn) -> None:
        await self.delete_session(session_id)
        await super().add_turn(session_id, turn)


class FailsOnceStore(InMemorySessionStore):
    """A store whose first save fails."""

    failed: list[bool] = Field(default_factory=list)

    async def add_turn(self, session_id: str, turn: Turn) -> None:
        if not self.failed:
            self.failed.append(True)
            msg = "the database is down"
            raise RuntimeError(msg)
        await super().add_turn(session_id, turn)


class SpendingEndlessCompactor(FakeCompactor):
    """A Compactor that records a spend, then never finishes."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    started: asyncio.Event = Field(default_factory=asyncio.Event)

    async def compact(
        self,
        conversation: Conversation,
        *,
        completion_runner: CompletionRunner,
        model: Model,
    ) -> Conversation:
        ledger_of(completion_runner).record("summarizer", "summary", SUMMARY_SPEND)
        self.started.set()
        await asyncio.Event().wait()
        return conversation


async def test_a_deleted_session_cannot_run_a_turn_or_report_its_spend() -> None:
    harness = make_harness()
    session = await start_session(harness, HELPER)
    await harness.delete_session(session.id)

    with pytest.raises(SessionNotFoundError):
        await session.run_turn("hello")
    with pytest.raises(SessionNotFoundError):
        await session.get_spend()


async def test_a_session_lost_while_a_completed_turn_is_saved_raises_session_not_found() -> None:
    session = await make_session(store=DeletingStore())

    with pytest.raises(SessionNotFoundError):
        await session.run_turn("hello")


async def test_a_session_lost_while_a_failed_turn_is_saved_still_raises_the_agents_error() -> None:
    agent = FailingAgent(
        instructions="x",
        name="helper",
        model=SMALL,
        error=ValueError("the agent broke"),
        spent={"small": FAKE_SPEND},
    )
    session = await make_session(agent, store=DeletingStore())

    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("hello")

    assert chain_text(caught.value) == (
        "TurnFailedError: Cannot run turn"
        " <- AgentFailedError: Cannot run agent"
        " <- ValueError: the agent broke"
    )


async def test_a_completed_turn_that_cannot_be_saved_leaves_the_session_usable() -> None:
    session = await make_session(store=FailsOnceStore())

    with pytest.raises(RuntimeError, match="the database is down"):
        await session.run_turn("one")
    turn = await session.run_turn("two")

    assert [stored.id for stored in (await session.get_conversation()).turns] == [turn.id]


async def test_a_turn_cancelled_in_its_compaction_is_stored_failed_with_the_summary_spend() -> None:
    compactor = SpendingEndlessCompactor(after_turns=1)
    session = await make_session(compactor=compactor)
    await session.run_turn("one")
    before = await session.get_conversation()
    task = asyncio.create_task(session.run_turn("two"))
    await within(compactor.started.wait())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    after = await session.get_conversation()
    [*earlier, failed] = after.turns
    assert earlier == before.turns
    assert failed.is_failed
    assert by_model(failed) == {"summarizer": SUMMARY_SPEND}
    assert after.compaction == before.compaction


async def make_adding_session(monkeypatch: pytest.MonkeyPatch, limit: int) -> AgentSession:
    call = litellm_tool_call("c1", "add", '{"a": 1, "b": 2}')
    fake_litellm(monkeypatch, litellm_response(None, tool_calls=[call]), litellm_response("3"))
    model = Model(litellm_id="openai/gpt-4o")
    return await make_session(make_agent(model, [python_tool("add")], max_model_calls=limit))


async def test_a_turn_that_needs_more_calls_than_the_limit_of_the_agent_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = await make_adding_session(monkeypatch, 1)

    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("add")

    assert "1 calls made, the limit is 1" in chain_text(caught.value)


async def test_a_turn_that_needs_as_many_calls_as_the_limit_of_the_agent_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = await make_adding_session(monkeypatch, 2)

    turn = await session.run_turn("add")

    assert turn.response_messages[-1].text == "3"


async def test_the_call_of_a_compaction_is_not_counted_against_the_call_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_litellm(monkeypatch, litellm_response("one"), litellm_response("two"))
    agent = make_agent(Model(litellm_id="openai/gpt-4o"), max_model_calls=1)
    session = await make_session(agent, compactor=FakeCompactor(after_turns=1))
    await session.run_turn("one")

    turn = await session.run_turn("two")

    assert turn.response_messages[-1].text == "two"
    assert set(by_model(turn)) == {"summarizer", "gpt-4o"}


async def test_the_end_of_a_turn_logs_the_offered_tools_and_the_model_it_was_given(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session()
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    await session.run_turn("hello", model=LARGE, tools=[python_tool("add"), python_tool("greet")])

    [finished] = logged(caplog.records, "turn_finished")
    assert finished.requested_litellm_id == "test/large"  # type: ignore[attr-defined]
    assert finished.offered_tool_names == ["add", "greet"]  # type: ignore[attr-defined]


async def test_the_end_of_a_turn_logs_the_reasoning_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    spend = Spend(input_tokens=3, output_tokens=2, reasoning_tokens=4, cost_usd=0.5)
    reply = Message(role="assistant", parts=[TextPart(text="ok")])
    agent = ReturningAgent(
        instructions="x", name="helper", model=SMALL, response=[reply], spent={"small": spend}
    )
    session = await make_session(agent)
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    await session.run_turn("hello")

    [finished] = logged(caplog.records, "turn_finished")
    assert finished.reasoning_tokens == 4  # type: ignore[attr-defined]


async def test_a_failed_and_a_cancelled_turn_end_with_the_whole_set_of_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="buckwheat")
    failing = FailingAgent(
        instructions="x",
        name="helper",
        model=SMALL,
        error=ValueError("broke"),
        spent={"small": FAKE_SPEND},
    )
    with pytest.raises(TurnFailedError):
        await (await make_session(failing)).run_turn("hello")
    blocker = BlockingAgent(
        instructions="x", name="helper", model=SMALL, spent={"small": FAKE_SPEND}
    )
    task = asyncio.create_task((await make_session(blocker)).run_turn("hello"))
    await within(blocker.started.get())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    failed, cancelled = logged(caplog.records, "turn_finished")
    assert (failed.status, cancelled.status) == ("failed", "cancelled")  # type: ignore[attr-defined]
    check_schema(failed)
    check_schema(cancelled)
