"""A Session lets its Compaction replace the Turns before each Turn, whatever the plugin decides."""

import pytest

from buckwheat.exceptions import (
    CompactionFailedError,
    ConfigError,
    ModelFailedError,
    TurnFailedError,
)
from buckwheat.memory.in_memory import InMemoryMemory
from buckwheat.model import Model
from buckwheat.session import Session
from fakes import (
    HELPER,
    SUMMARY_COST,
    SUMMARY_USAGE,
    DropCompaction,
    FailingAgent,
    FakeCompaction,
    RecordingAgent,
    make_manager,
)

WINDOWED = {
    "small": Model(litellm_model_id="test/small", context_window=100),
    "large": Model(litellm_model_id="test/large", context_window=200),
}


async def open_session(
    compaction: FakeCompaction | DropCompaction | None, memory: InMemoryMemory | None = None
) -> Session:
    manager = make_manager(
        HELPER, models=WINDOWED, memory=memory or InMemoryMemory(), compaction=compaction
    )
    return await manager.create_session("helper")


async def send(session: Session, count: int) -> None:
    for i in range(count):
        await session.send_turn(f"turn {i}")


async def test_the_compaction_sees_the_turns_the_models_and_the_stored_context_every_turn() -> None:
    compaction = FakeCompaction()
    memory = InMemoryMemory()
    session = await open_session(compaction, memory)

    await send(session, 2)

    [(first_window, first_turns, first_context), (_, second_turns, second_context)] = (
        compaction.calls
    )
    assert first_window == 100
    assert (len(first_turns), len(second_turns)) == (0, 1)
    assert (first_context, second_context) == (None, 15)  # the fake Agent's 10 in and 5 out


async def test_compact_is_called_only_when_the_trigger_says_yes_with_the_models() -> None:
    compaction = FakeCompaction(after_turns=2)
    session = await open_session(compaction)
    await send(session, 2)
    assert compaction.compacted_with == []

    await session.send_turn("turn 2")

    assert compaction.compacted_with == [WINDOWED["small"]]


async def test_a_compaction_with_a_model_name_gets_that_model_to_call() -> None:
    compaction = FakeCompaction(after_turns=1, model_name="large")
    session = await open_session(compaction)

    await send(session, 2)  # the Turns themselves use the small Model

    assert compaction.compacted_with == [WINDOWED["large"]]
    assert compaction.calls[0][0] == 100


async def test_the_models_params_of_a_compaction_win_over_the_models_own() -> None:
    compaction = FakeCompaction(
        after_turns=1, model_name="large", model_params={"temperature": 0, "max_tokens": 50}
    )
    session = await open_session(compaction)

    await send(session, 2)

    [model] = compaction.compacted_with
    assert model.litellm_params == {"temperature": 0, "max_tokens": 50}
    assert WINDOWED["large"].litellm_params == {}  # the configured Model itself is unchanged


async def test_a_compaction_without_params_gets_the_model_as_it_is() -> None:
    compaction = FakeCompaction(after_turns=1)
    session = await open_session(compaction)

    await send(session, 2)

    assert compaction.compacted_with == [WINDOWED["small"]]


async def test_the_window_the_compaction_gets_is_that_of_the_model_the_turn_asked_for() -> None:
    compaction = FakeCompaction()
    session = await open_session(compaction)

    await session.send_turn("hi", requested_model_name="large")

    assert compaction.calls[0][0] == 200


async def test_a_compaction_that_returns_none_leaves_the_turns_alone() -> None:
    memory = InMemoryMemory()
    session = await open_session(FakeCompaction(after_turns=100), memory)

    await send(session, 5)

    assert len(await memory.list_turns(session.session_id)) == 5
    assert len(await session.history()) == 10


async def test_the_turns_a_compaction_returns_take_the_place_of_all_the_turns() -> None:
    memory = InMemoryMemory()
    session = await open_session(FakeCompaction(after_turns=4, keep=2), memory)
    await send(session, 4)

    await session.send_turn("turn 4")

    turns = await memory.list_turns(session.session_id)
    assert [turn.user_message.text for turn in turns] == ["SUMMARY", "turn 2", "turn 3", "turn 4"]


async def test_the_agent_gets_the_summary_the_kept_turns_and_the_new_message() -> None:
    agent = RecordingAgent(instructions="Be brief.", model_name="small")
    session = await make_manager(
        agent, compaction=FakeCompaction(after_turns=3, keep=1)
    ).create_session("helper")
    await send(session, 3)

    await session.send_turn("turn 3")

    assert [m.text for m in agent.calls[-1].history] == [
        "SUMMARY",
        "turn 2",
        "echo: turn 2",
        "turn 3",
    ]


async def test_the_history_after_a_compaction_is_the_summary_then_the_kept_turns() -> None:
    session = await open_session(FakeCompaction(after_turns=3, keep=1))
    await send(session, 4)

    assert [m.text for m in await session.history()] == [
        "SUMMARY",
        "turn 2",
        "echo: turn 2",
        "turn 3",
        "echo: turn 3",
    ]


async def test_the_cost_of_the_compaction_lands_on_the_turn_that_needed_it() -> None:
    session = await open_session(FakeCompaction(after_turns=2, keep=1))
    await send(session, 2)

    turn = await session.send_turn("turn 2")

    spend = turn.spend["summarizer"]
    assert (spend.usage, spend.cost) == (SUMMARY_USAGE, SUMMARY_COST)


async def test_a_failed_compaction_fails_the_turn_keeps_its_cost_and_changes_no_turns() -> None:
    compaction = FakeCompaction(after_turns=2, error=ModelFailedError("Cannot read reply: no text"))
    memory = InMemoryMemory()
    session = await open_session(compaction, memory)
    await send(session, 2)
    before = await memory.list_turns(session.session_id)

    with pytest.raises(TurnFailedError, match="Cannot read reply: no text"):
        await session.send_turn("turn 2")

    [*kept, failed] = await memory.list_turns(session.session_id)
    assert kept == before
    assert failed.error_message is not None
    assert failed.response_messages == []
    assert failed.spend["summarizer"].usage == SUMMARY_USAGE


async def test_a_failure_of_the_compaction_is_labeled_and_keeps_its_cause() -> None:
    compaction = FakeCompaction(after_turns=2, error=ModelFailedError("Cannot read reply: no text"))
    session = await open_session(compaction)
    await send(session, 2)

    with pytest.raises(TurnFailedError) as error:
        await session.send_turn("turn 2")

    assert str(error.value) == (
        "CompactionFailedError: Cannot compact history "
        "(Caused by ModelFailedError: Cannot read reply: no text)"
    )
    failure = error.value.__cause__
    assert isinstance(failure, CompactionFailedError)
    assert isinstance(failure.__cause__, ModelFailedError)


async def test_a_failure_of_the_trigger_is_labeled_too(caplog: pytest.LogCaptureFixture) -> None:
    cause = ConfigError("Missing 'context_window': unknown for the Turn's Model")
    session = await open_session(FakeCompaction(trigger_error=cause))

    with pytest.raises(TurnFailedError) as error:
        await session.send_turn("turn 0")

    assert str(error.value) == (
        "CompactionFailedError: Cannot compact history (Caused by ConfigError)"
    )
    assert "Missing 'context_window'" in caplog.text


async def test_a_session_without_compaction_never_compacts() -> None:
    session = await open_session(None)

    await send(session, 5)

    assert len(await session.history()) == 10


async def test_a_compaction_with_no_model_call_can_just_drop_the_old_turns() -> None:
    agent = RecordingAgent(instructions="Be brief.", model_name="small")
    memory = InMemoryMemory()
    session = await make_manager(agent, memory=memory, compaction=DropCompaction()).create_session(
        "helper"
    )
    await send(session, 3)

    turn = await session.send_turn("turn 3")

    assert [m.text for m in agent.calls[-1].history] == ["turn 2", "echo: turn 2", "turn 3"]
    assert list(turn.spend) == ["test/small"]  # only the Agent called a model


async def test_after_a_compaction_the_context_is_unknown_until_a_turn_completes() -> None:
    memory = InMemoryMemory()
    compaction = FakeCompaction(after_turns=2, keep=1)
    session = await open_session(compaction, memory)
    await send(session, 2)

    await session.send_turn("turn 2")  # compacts, then runs: the Agent's call sets it again

    assert await memory.get_context_tokens(session.session_id) == 15


async def test_a_turn_that_fails_after_a_compaction_leaves_the_context_unknown() -> None:
    memory = InMemoryMemory()
    compaction = FakeCompaction(after_turns=2, keep=1)
    manager = make_manager(HELPER, memory=memory, compaction=compaction)
    session = await manager.create_session("helper")
    await send(session, 2)
    failing = FailingAgent(
        instructions="Be brief.",
        model_name="small",
        error=RuntimeError("x"),
        spent={},
    )
    failing_manager = make_manager(failing, memory=memory, compaction=compaction)
    same_session = await failing_manager.get_session(session.session_id)

    with pytest.raises(TurnFailedError):
        await same_session.send_turn("turn 2")

    assert await memory.get_context_tokens(session.session_id) is None
