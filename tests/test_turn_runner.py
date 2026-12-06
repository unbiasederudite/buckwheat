"""A TurnRunner runs one Turn: compacts, runs the Agent, stores the Turn, then reports."""

import asyncio

import pytest

from buckwheat.agents.base import Agent
from buckwheat.compactor import ConfiguredCompactor
from buckwheat.exceptions import AgentFailedError, CompactionFailedError, TurnFailedError
from buckwheat.memory.in_memory import InMemoryMemory
from buckwheat.tools.python import PythonTool
from buckwheat.turn import Turn
from buckwheat.turn_runner import TurnRequest, TurnRunner
from buckwheat.turn_saver import TurnSaver
from fakes import (
    FAKE_USAGE,
    MODELS,
    SMALL,
    BlockingAgent,
    EchoAgent,
    FailingAgent,
    FakeCompaction,
    RecordingAgent,
    make_turn,
)

HELPER = EchoAgent(instructions="Be brief.", model_name="small")
ADD = PythonTool(path="tool_samples:add")


async def open_runner(
    agent: Agent = HELPER,
    memory: InMemoryMemory | None = None,
    compaction: FakeCompaction | None = None,
    turns: list[Turn] | None = None,
) -> tuple[TurnRunner, InMemoryMemory, str]:
    memory = memory or InMemoryMemory()
    session_id = await memory.create_session("helper")
    for turn in turns or []:
        await memory.add_turn(session_id, turn)
    compactor = None if compaction is None else ConfiguredCompactor(compaction, MODELS, memory)
    return TurnRunner(agent, memory, TurnSaver(memory), compactor), memory, session_id


async def run(runner: TurnRunner, session_id: str, text: str = "hello") -> Turn:
    return await runner.run(TurnRequest(session_id, "turn-1", text, SMALL, {"add": ADD}))


async def test_a_completed_turn_is_returned_and_stored_with_everything_known_about_it() -> None:
    runner, memory, session_id = await open_runner()

    turn = await run(runner, session_id)

    assert await memory.list_turns(session_id) == [turn]
    assert turn.turn_id == "turn-1"
    assert turn.requested_model_id == SMALL.litellm_model_id
    assert turn.offered_tool_names == ["add"]
    assert turn.user_message.text == "hello"
    assert [message.text for message in turn.response_messages] == ["echo: hello"]
    assert turn.usage == FAKE_USAGE
    assert turn.error_message is None


async def test_the_context_size_of_a_completed_turn_is_stored() -> None:
    runner, memory, session_id = await open_runner()

    await run(runner, session_id)

    assert await memory.get_context_tokens(session_id) == 15  # the fake Agent's 10 in and 5 out


async def test_the_agent_gets_the_completed_turns_and_then_the_new_message() -> None:
    agent = RecordingAgent(instructions="Be brief.", model_name="small")
    runner, _, session_id = await open_runner(agent, turns=[make_turn("old")])

    await run(runner, session_id, "new")

    [call] = agent.calls
    assert [message.text for message in call.history] == ["old", "re: old", "new"]


async def test_a_failed_turn_is_stored_with_its_spend_and_raised_as_a_turn_error() -> None:
    agent = FailingAgent(
        instructions="Be brief.",
        model_name="small",
        error=AgentFailedError("Cannot run graph"),
        spent=make_turn("x").spend,
    )
    runner, memory, session_id = await open_runner(agent)

    with pytest.raises(TurnFailedError, match="Cannot run graph") as raised:
        await run(runner, session_id)

    assert isinstance(raised.value.__cause__, AgentFailedError)
    [stored] = await memory.list_turns(session_id)
    assert stored.error_message == "AgentFailedError: Cannot run graph"
    assert stored.response_messages == []
    assert stored.spend == make_turn("x").spend
    assert await memory.get_context_tokens(session_id) is None


async def test_a_cancelled_turn_is_stored_as_failed_and_the_cancellation_is_raised() -> None:
    agent = BlockingAgent(instructions="Be brief.", model_name="small")
    runner, memory, session_id = await open_runner(agent)
    task = asyncio.create_task(run(runner, session_id))
    await agent.started.get()

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    [stored] = await memory.list_turns(session_id)
    assert stored.error_message is not None
    assert stored.response_messages == []


async def test_a_failed_compaction_fails_the_turn_without_running_the_agent() -> None:
    agent = RecordingAgent(instructions="Be brief.", model_name="small")
    compaction = FakeCompaction(after_turns=1, error=RuntimeError("boom"))
    runner, memory, session_id = await open_runner(
        agent, compaction=compaction, turns=[make_turn("a")]
    )

    with pytest.raises(TurnFailedError) as raised:
        await run(runner, session_id)

    assert isinstance(raised.value.__cause__, CompactionFailedError)
    assert agent.calls == []
    assert [turn.error_message is None for turn in await memory.list_turns(session_id)] == [
        True,
        False,
    ]
