"""A Session lets its Agent's Compactor replace the stored Conversation before each Turn."""

import pytest

from buckwheat.exceptions import TurnFailedError
from buckwheat.session_stores.in_memory import InMemorySessionStore
from error_support import chain_text
from fakes import (
    HELPER,
    SMALL,
    SPENT,
    SUMMARY_SPEND,
    WINDOWED_LARGE,
    WINDOWED_SMALL,
    AgentSession,
    FailingAgent,
    FakeCompactor,
    RecordingAgent,
    by_model,
    make_harness,
    make_session,
    reopen_session,
)

AGENT = HELPER.model_copy(update={"model": WINDOWED_SMALL})


async def make_compacted_session(
    compactor: FakeCompactor | None,
    store: InMemorySessionStore | None = None,
) -> AgentSession:
    return await make_session(AGENT, store=store or InMemorySessionStore(), compactor=compactor)


async def send(session: AgentSession, count: int) -> None:
    for i in range(count):
        await session.run_turn(f"turn {i}")


async def test_the_compactor_sees_the_conversation_window_and_stored_context_every_turn() -> None:
    compactor = FakeCompactor()
    store = InMemorySessionStore()
    session = await make_compacted_session(compactor, store)

    await send(session, 2)

    [(first_window, first_turns, first_context), (_, second_turns, second_context)] = (
        compactor.calls
    )
    assert first_window == 100
    assert (len(first_turns.turns), len(second_turns.turns)) == (0, 1)
    assert (first_context, second_context) == (None, 15)  # the fake Agent's 10 in and 5 out


async def test_the_window_the_compactor_gets_is_that_of_the_model_the_turn_asked_for() -> None:
    compactor = FakeCompactor()
    session = await make_compacted_session(compactor)

    await session.run_turn("hi", model=WINDOWED_LARGE)

    assert compactor.calls[0][0] == 200


async def test_the_agent_gets_the_summary_the_kept_turns_and_the_new_message() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=SMALL)
    session = await make_session(agent, compactor=FakeCompactor(after_turns=3, keep=1))
    await send(session, 3)

    await session.run_turn("turn 3")

    assert [m.text for m in agent.calls[-1].messages] == [
        "SUMMARY",
        "turn 2",
        "echo: turn 2",
        "turn 3",
    ]


async def test_the_cost_of_a_compaction_lands_on_the_turn_that_needed_it() -> None:
    session = await make_compacted_session(FakeCompactor(after_turns=2, keep=1))
    await send(session, 2)

    turn = await session.run_turn("turn 2")

    spend = by_model(turn)["summarizer"]
    assert spend == SUMMARY_SPEND


async def test_a_failure_of_should_compact_is_labeled_too(caplog: pytest.LogCaptureFixture) -> None:
    cause = ValueError("Missing 'context_window': unknown for the Turn's Model")
    session = await make_compacted_session(FakeCompactor(trigger_error=cause))

    with pytest.raises(TurnFailedError) as error:
        await session.run_turn("turn 0")

    assert chain_text(error.value) == (
        "TurnFailedError: Cannot run turn"
        " <- CompactorFailedError: Cannot compact conversation"
        " <- ValueError: Missing 'context_window': unknown for the Turn's Model"
    )
    assert "Missing 'context_window'" in caplog.text


async def test_a_turn_that_fails_after_a_compaction_leaves_the_context_size_of_the_kept_turn() -> (
    None
):
    store = InMemorySessionStore()
    compactor = FakeCompactor(after_turns=2, keep=1)
    session = await make_session(HELPER, store=store, compactor=compactor)
    await send(session, 2)
    failing = FailingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        error=RuntimeError("x"),
        spent=SPENT,
        compactor=compactor,
    )
    harness = make_harness(store=store)
    same_session = await reopen_session(harness, session.id, failing)

    with pytest.raises(TurnFailedError):
        await same_session.run_turn("turn 2")

    stored = (await store.get_conversation(session.id)).turns
    assert [bool(turn.response_messages) for turn in stored] == [
        True,
        False,
    ]  # the kept Turn, and the failed one
    assert (await store.get_conversation(session.id)).context_size == 15
