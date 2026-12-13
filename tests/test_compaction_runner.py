"""A CompactionRunner shortens the stored Conversation when its Compactor says so."""

import asyncio

import pytest

from buckwheat.exceptions import CompactorFailedError, ModelFailedError
from buckwheat.model import CompletionRunner, Model
from buckwheat.session.compaction_request import CompactionRequest
from buckwheat.session.compaction_runner import CompactionRunner
from buckwheat.session.stored_session import StoredSession
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.turn import Turn
from fakes import LARGE, SMALL, FakeCompactor, make_turn


async def open_session(store: InMemorySessionStore, turns: list[Turn]) -> str:
    session_id = await store.create_session()
    for turn in turns:
        await store.add_turn(session_id, turn)
    return session_id


async def compact(
    compactor: FakeCompactor,
    store: InMemorySessionStore,
    turns: list[Turn],
    model: Model = SMALL,
    completion_runner: CompletionRunner | None = None,
) -> list[str]:
    session_id = await open_session(store, turns)
    runner = CompactionRunner(StoredSession(store, session_id))
    conversation = await store.get_conversation(session_id)
    request = CompactionRequest(
        conversation=conversation,
        compactor=compactor,
        completion_runner=completion_runner or CompletionRunner(),
        turn_model=model,
    )
    kept = await runner.compact(request)
    return [message.text for message in kept.context]


async def test_it_returns_the_history_unchanged_and_stores_nothing_if_the_trigger_says_no() -> None:
    store = InMemorySessionStore()
    turns = [make_turn("a"), make_turn("b")]
    compactor = FakeCompactor(after_turns=3)

    texts = await compact(compactor, store, turns)

    assert texts == ["a", "re: a", "b", "re: b"]
    assert compactor.compacted_with == []
    [session_id] = await store.get_sessions()
    assert (await store.get_conversation(session_id)).turns == turns


async def test_it_stores_the_compacted_history_and_returns_it_if_triggered() -> None:
    store = InMemorySessionStore()
    turns = [make_turn(text) for text in "abcd"]
    compactor = FakeCompactor(after_turns=4, keep=1)

    texts = await compact(compactor, store, turns)

    assert texts == ["SUMMARY", "d", "re: d"]
    [session_id] = await store.get_sessions()
    stored = await store.get_conversation(session_id)
    assert stored.compaction is not None
    assert stored.compaction.summary is not None
    assert stored.compaction.summary.text == "SUMMARY"
    assert stored.turns == turns[-1:]


async def test_it_calls_the_compactions_own_model_with_its_params_if_one_is_named() -> None:
    compactor = FakeCompactor(after_turns=1, model=LARGE, model_params={"temperature": 0.9})

    await compact(compactor, InMemorySessionStore(), [make_turn("a")], model=SMALL)

    [used] = compactor.compacted_with
    assert used.litellm_id == LARGE.litellm_id
    assert used.litellm_params["temperature"] == 0.9


async def test_it_calls_the_turns_model_if_the_compaction_names_none() -> None:
    compactor = FakeCompactor(after_turns=1)

    await compact(compactor, InMemorySessionStore(), [make_turn("a")], model=SMALL)

    [used] = compactor.compacted_with
    assert used.litellm_id == SMALL.litellm_id


async def test_it_raises_a_compaction_error_with_the_cause_and_keeps_the_turns_if_it_fails() -> (
    None
):
    store = InMemorySessionStore()
    turns = [make_turn("a")]
    compactor = FakeCompactor(after_turns=1, error=ModelFailedError("Cannot read response"))

    with pytest.raises(CompactorFailedError, match="Cannot compact conversation") as raised:
        await compact(compactor, store, turns)

    assert isinstance(raised.value.__cause__, ModelFailedError)
    [session_id] = await store.get_sessions()
    assert (await store.get_conversation(session_id)).turns == turns


async def test_it_lets_a_cancellation_through_and_keeps_the_turns() -> None:
    store = InMemorySessionStore()
    turns = [make_turn("a")]
    compactor = FakeCompactor(after_turns=1, error=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await compact(compactor, store, turns)

    [session_id] = await store.get_sessions()
    assert (await store.get_conversation(session_id)).turns == turns


async def test_the_kept_turns_are_stored_as_they_were() -> None:
    store = InMemorySessionStore()
    turns = [make_turn(text) for text in "abcd"]
    session_id = await open_session(store, turns)
    runner = CompactionRunner(StoredSession(store, session_id))
    conversation = await store.get_conversation(session_id)
    compactor = FakeCompactor(after_turns=4, keep=1)

    await runner.compact(CompactionRequest(conversation, compactor, CompletionRunner(), SMALL))

    assert (await store.get_conversation(session_id)).turns == turns[-1:]
