"""Real calls: Turns that run side by side, a sync graph and a cancelled request."""

import asyncio

import pytest

import sample_graphs
from fakes import by_model
from live_support import LIVE, live_session

pytestmark = LIVE


async def test_turns_that_run_at_the_same_time_keep_their_own_answers_and_spend() -> None:
    words = ["alpha", "beta", "gamma"]
    sessions = [await live_session([]) for _ in words]

    prompts = [f"Reply with the single word: {word}." for word in words]

    turns = await asyncio.gather(
        *(session.run_turn(prompt) for session, prompt in zip(sessions, prompts, strict=True))
    )

    for session, word, turn in zip(sessions, words, turns, strict=True):
        assert word in turn.response_messages[-1].text.lower()
        assert turn.spend.input_tokens > 0
        assert len(turn.model_calls) == 1
        assert await session.get_spend() == turn.spend


async def test_a_graph_with_a_sync_node_makes_a_real_call() -> None:
    session = await live_session([], function=sample_graphs.build_single_sync)

    turn = await session.run_turn("Reply with the single word: pong.")

    assert "pong" in turn.response_messages[-1].text.lower()
    [model_id] = by_model(turn)
    assert model_id.startswith("gpt-6-luna")
    assert turn.spend.output_tokens > 0


async def test_a_turn_cancelled_while_the_model_answers_leaves_the_session_usable() -> None:
    session = await live_session([])

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await session.run_turn("Write a story of at least one thousand words.")
    turn = await session.run_turn("Reply with the single word: pong.")

    assert "pong" in turn.response_messages[-1].text.lower()
    assert await session.get_messages() == [turn.user_message, *turn.response_messages]
