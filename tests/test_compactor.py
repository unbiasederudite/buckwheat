"""A ConfiguredCompactor shortens the stored Turns when its Compaction says so."""

import asyncio

import pytest

from buckwheat.compactor import ConfiguredCompactor
from buckwheat.exceptions import CompactionFailedError, ModelFailedError
from buckwheat.ledger import SpendLedger
from buckwheat.memory.in_memory import InMemoryMemory
from buckwheat.model import Model
from buckwheat.turn import Turn, completed_messages
from fakes import LARGE, MODELS, SMALL, FakeCompaction, make_turn


async def open_session(memory: InMemoryMemory, turns: list[Turn]) -> str:
    session_id = await memory.create_session("helper")
    for turn in turns:
        await memory.add_turn(session_id, turn)
    return session_id


async def compact(
    compaction: FakeCompaction,
    memory: InMemoryMemory,
    turns: list[Turn],
    model: Model = SMALL,
    spend_ledger: SpendLedger | None = None,
) -> list[str]:
    session_id = await open_session(memory, turns)
    compactor = ConfiguredCompactor(compaction, MODELS, memory)
    kept = await compactor.compact_turns(session_id, model, turns, spend_ledger or SpendLedger())
    return [message.text for message in completed_messages(kept)]


async def test_it_returns_the_history_unchanged_and_stores_nothing_if_the_trigger_says_no() -> None:
    memory = InMemoryMemory()
    turns = [make_turn("a"), make_turn("b")]
    compaction = FakeCompaction(after_turns=3)

    texts = await compact(compaction, memory, turns)

    assert texts == ["a", "re: a", "b", "re: b"]
    assert compaction.compacted_with == []
    [session_id] = await memory.list_sessions()
    assert await memory.list_turns(session_id) == turns


async def test_it_stores_the_compacted_turns_and_returns_their_messages_if_triggered() -> None:
    memory = InMemoryMemory()
    turns = [make_turn(text) for text in "abcd"]
    compaction = FakeCompaction(after_turns=4, keep=1)

    texts = await compact(compaction, memory, turns)

    assert texts == ["SUMMARY", "d", "re: d"]
    [session_id] = await memory.list_sessions()
    assert [turn.user_message.text for turn in await memory.list_turns(session_id)] == [
        "SUMMARY",
        "d",
    ]


async def test_it_calls_the_compactions_own_model_with_its_params_if_one_is_named() -> None:
    compaction = FakeCompaction(
        after_turns=1, model_name="large", model_params={"temperature": 0.9}
    )

    await compact(compaction, InMemoryMemory(), [make_turn("a")], model=SMALL)

    [used] = compaction.compacted_with
    assert used.litellm_model_id == LARGE.litellm_model_id
    assert used.litellm_params["temperature"] == 0.9


async def test_it_calls_the_turns_model_if_the_compaction_names_none() -> None:
    compaction = FakeCompaction(after_turns=1)

    await compact(compaction, InMemoryMemory(), [make_turn("a")], model=SMALL)

    [used] = compaction.compacted_with
    assert used.litellm_model_id == SMALL.litellm_model_id


async def test_it_raises_a_compaction_error_with_the_cause_and_keeps_the_turns_if_it_fails() -> (
    None
):
    memory = InMemoryMemory()
    turns = [make_turn("a")]
    compaction = FakeCompaction(after_turns=1, error=ModelFailedError("Cannot read reply"))

    with pytest.raises(CompactionFailedError, match="Cannot compact history") as raised:
        await compact(compaction, memory, turns)

    assert isinstance(raised.value.__cause__, ModelFailedError)
    [session_id] = await memory.list_sessions()
    assert await memory.list_turns(session_id) == turns


async def test_it_lets_a_cancellation_through_and_keeps_the_turns() -> None:
    memory = InMemoryMemory()
    turns = [make_turn("a")]
    compaction = FakeCompaction(after_turns=1, error=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await compact(compaction, memory, turns)

    [session_id] = await memory.list_sessions()
    assert await memory.list_turns(session_id) == turns
