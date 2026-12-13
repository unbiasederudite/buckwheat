"""A Session lets its Compactor replace the Turns before each Turn, whatever the plugin decides."""

import pytest

from buckwheat.exceptions import (
    CompactorFailedError,
    ConfigError,
    ModelFailedError,
    TurnFailedError,
)
from buckwheat.model import Model
from buckwheat.session_stores.in_memory import InMemorySessionStore
from fakes import (
    HELPER,
    SMALL,
    SUMMARY_SPEND,
    SUMMARY_TOKENS,
    AgentSession,
    DropCompactor,
    FailingAgent,
    FakeCompactor,
    RecordingAgent,
    by_model,
    make_harness,
    make_session,
    reopen_session,
    tokens,
)

WINDOWED_SMALL = Model(litellm_id="test/small", context_window=100)
WINDOWED_LARGE = Model(litellm_id="test/large", context_window=200)
AGENT = HELPER.model_copy(update={"model": WINDOWED_SMALL})


async def open_session(
    compactor: FakeCompactor | DropCompactor | None,
    store: InMemorySessionStore | None = None,
) -> AgentSession:
    return await make_session(AGENT, store=store or InMemorySessionStore(), compactor=compactor)


async def send(session: AgentSession, count: int) -> None:
    for i in range(count):
        await session.run_turn(f"turn {i}")


async def test_the_compaction_sees_the_turns_the_models_and_the_stored_context_every_turn() -> None:
    compactor = FakeCompactor()
    store = InMemorySessionStore()
    session = await open_session(compactor, store)

    await send(session, 2)

    [(first_window, first_turns, first_context), (_, second_turns, second_context)] = (
        compactor.calls
    )
    assert first_window == 100
    assert (len(first_turns.turns), len(second_turns.turns)) == (0, 1)
    assert (first_context, second_context) == (None, 15)  # the fake Agent's 10 in and 5 out


async def test_compact_is_called_only_when_the_trigger_says_yes_with_the_models() -> None:
    compactor = FakeCompactor(after_turns=2)
    session = await open_session(compactor)
    await send(session, 2)
    assert compactor.compacted_with == []

    await session.run_turn("turn 2")

    assert compactor.compacted_with == [WINDOWED_SMALL]


async def test_a_compaction_with_a_model_name_gets_that_model_to_call() -> None:
    compactor = FakeCompactor(after_turns=1, model=WINDOWED_LARGE)
    session = await open_session(compactor)

    await send(session, 2)  # the Turns themselves use the small Model

    assert compactor.compacted_with == [WINDOWED_LARGE]
    assert compactor.calls[0][0] == 100


async def test_the_models_params_of_a_compaction_win_over_the_models_own() -> None:
    compactor = FakeCompactor(
        after_turns=1, model=WINDOWED_LARGE, model_params={"temperature": 0, "max_tokens": 50}
    )
    session = await open_session(compactor)

    await send(session, 2)

    [model] = compactor.compacted_with
    assert model.litellm_params == {"temperature": 0, "max_tokens": 50}
    assert WINDOWED_LARGE.litellm_params == {}  # the configured Model itself is unchanged


async def test_a_compaction_without_params_gets_the_model_as_it_is() -> None:
    compactor = FakeCompactor(after_turns=1)
    session = await open_session(compactor)

    await send(session, 2)

    assert compactor.compacted_with == [WINDOWED_SMALL]


async def test_the_window_the_compaction_gets_is_that_of_the_model_the_turn_asked_for() -> None:
    compactor = FakeCompactor()
    session = await open_session(compactor)

    await session.run_turn("hi", model=WINDOWED_LARGE)

    assert compactor.calls[0][0] == 200


async def test_a_compaction_that_returns_none_leaves_the_turns_alone() -> None:
    store = InMemorySessionStore()
    session = await open_session(FakeCompactor(after_turns=100), store)

    await send(session, 5)

    assert len((await store.get_conversation(session.id)).turns) == 5
    assert len(await session.get_messages()) == 10


async def test_the_turns_a_compaction_returns_take_the_place_of_all_the_turns() -> None:
    store = InMemorySessionStore()
    session = await open_session(FakeCompactor(after_turns=4, keep=2), store)
    await send(session, 4)

    await session.run_turn("turn 4")

    stored = await store.get_conversation(session.id)
    assert stored.compaction is not None
    assert stored.compaction.summary is not None
    assert stored.compaction.summary.text == "SUMMARY"
    assert [turn.user_message.text for turn in stored.turns] == ["turn 2", "turn 3", "turn 4"]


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


async def test_the_messages_after_a_compaction_are_those_of_the_kept_turns_only() -> None:
    session = await open_session(FakeCompactor(after_turns=3, keep=1))
    await send(session, 4)

    assert [m.text for m in await session.get_messages()] == [
        "turn 2",
        "echo: turn 2",
        "turn 3",
        "echo: turn 3",
    ]


async def test_the_cost_of_the_compaction_lands_on_the_turn_that_needed_it() -> None:
    session = await open_session(FakeCompactor(after_turns=2, keep=1))
    await send(session, 2)

    turn = await session.run_turn("turn 2")

    spend = by_model(turn)["summarizer"]
    assert spend == SUMMARY_SPEND


async def test_a_failed_compaction_fails_the_turn_keeps_its_cost_and_changes_no_turns() -> None:
    compactor = FakeCompactor(
        after_turns=2, error=ModelFailedError("Cannot read response: no text")
    )
    store = InMemorySessionStore()
    session = await open_session(compactor, store)
    await send(session, 2)
    before = (await store.get_conversation(session.id)).turns

    with pytest.raises(TurnFailedError, match="Cannot read response: no text"):
        await session.run_turn("turn 2")

    [*kept, failed] = (await store.get_conversation(session.id)).turns
    assert kept == before
    assert failed.response_messages == []
    assert failed.response_messages == []
    assert tokens(by_model(failed)["summarizer"]) == SUMMARY_TOKENS


async def test_a_failure_of_the_compaction_is_labeled_and_keeps_its_cause() -> None:
    compactor = FakeCompactor(
        after_turns=2, error=ModelFailedError("Cannot read response: no text")
    )
    session = await open_session(compactor)
    await send(session, 2)

    with pytest.raises(TurnFailedError) as error:
        await session.run_turn("turn 2")

    assert str(error.value) == (
        "CompactorFailedError: Cannot compact conversation "
        "(Caused by ModelFailedError: Cannot read response: no text)"
    )
    failure = error.value.__cause__
    assert isinstance(failure, CompactorFailedError)
    assert isinstance(failure.__cause__, ModelFailedError)


async def test_a_failure_of_the_trigger_is_labeled_too(caplog: pytest.LogCaptureFixture) -> None:
    cause = ConfigError("Missing 'context_window': unknown for the Turn's Model")
    session = await open_session(FakeCompactor(trigger_error=cause))

    with pytest.raises(TurnFailedError) as error:
        await session.run_turn("turn 0")

    assert str(error.value) == (
        "CompactorFailedError: Cannot compact conversation (Caused by ConfigError)"
    )
    assert "Missing 'context_window'" in caplog.text


async def test_a_session_without_compaction_never_compacts() -> None:
    session = await open_session(None)

    await send(session, 5)

    assert len(await session.get_messages()) == 10


async def test_a_compaction_with_no_model_call_can_just_drop_the_old_turns() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=SMALL)
    store = InMemorySessionStore()
    session = await make_session(agent, store=store, compactor=DropCompactor())
    await send(session, 3)

    turn = await session.run_turn("turn 3")

    assert [m.text for m in agent.calls[-1].messages] == ["turn 2", "echo: turn 2", "turn 3"]
    assert list(by_model(turn)) == ["test/small"]  # only the Agent called a model


async def test_after_a_compaction_the_next_completed_turn_gives_the_context_size() -> None:
    store = InMemorySessionStore()
    compactor = FakeCompactor(after_turns=2, keep=1)
    session = await open_session(compactor, store)
    await send(session, 2)

    await session.run_turn("turn 2")  # compacts, then runs: the Agent's call sets it again

    assert (await store.get_conversation(session.id)).context_size == 15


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
        spent={},
        compactor=compactor,
    )
    failing_manager = make_harness(failing, store=store)
    same_session = await reopen_session(failing_manager, session.id, failing)

    with pytest.raises(TurnFailedError):
        await same_session.run_turn("turn 2")

    assert (await store.get_conversation(session.id)).context_size == 15
