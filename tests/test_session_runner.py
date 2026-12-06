"""A Session checks a request, then runs its Turn inside the Session's turn slot."""

import pytest

from buckwheat.exceptions import NotAllowedError, SessionBusyError
from buckwheat.memory.in_memory import InMemoryMemory
from buckwheat.session import Session
from buckwheat.tools.python import PythonTool
from buckwheat.turn_runner import TurnRunner
from buckwheat.turn_saver import TurnSaver
from fakes import MODELS, RecordingAgent

TOOLS = {
    "add": PythonTool(path="tool_samples:add"),
    "add_async": PythonTool(path="tool_samples:add_async"),
}


async def open_session(
    memory: InMemoryMemory | None = None,
) -> tuple[Session, RecordingAgent]:
    memory = memory or InMemoryMemory()
    agent = RecordingAgent(instructions="Be brief.", model_name="small", tool_names=["add"])
    runner = TurnRunner(agent, memory, TurnSaver(memory))
    session_id = await memory.create_session("helper")
    session = Session(
        session_id,
        "helper",
        agent,
        MODELS,
        TOOLS,
        memory,
        runner,
    )
    return session, agent


async def test_the_turn_has_the_agents_defaults_if_nothing_is_chosen() -> None:
    session, agent = await open_session()

    turn = await session.send_turn("hello")

    [call] = agent.calls
    assert call.model.litellm_model_id == MODELS["small"].litellm_model_id
    assert list(call.tools) == ["add"]
    assert call.history[-1].text == "hello"
    assert turn.offered_tool_names == ["add"]


async def test_the_turn_has_the_chosen_model_and_tools() -> None:
    session, agent = await open_session()

    await session.send_turn("hello", "large", ["add_async", "add"])

    [call] = agent.calls
    assert call.model.litellm_model_id == MODELS["large"].litellm_model_id
    assert list(call.tools) == ["add_async", "add"]


async def test_no_tools_are_offered_if_the_list_is_empty() -> None:
    session, agent = await open_session()

    await session.send_turn("hello", offered_tool_names=[])

    assert agent.calls[0].tools == {}


async def test_every_turn_gets_its_own_id() -> None:
    session, _ = await open_session()

    first = await session.send_turn("one")
    second = await session.send_turn("two")

    assert first.turn_id
    assert first.turn_id != second.turn_id


@pytest.mark.parametrize(
    ("text", "model_name", "tool_names", "message"),
    [
        ("  ", None, None, "it is empty"),
        ("hi", "huge", None, "Unknown model 'huge'"),
        ("hi", None, ["sleep"], "Unknown tool 'sleep'"),
        ("hi", None, ["add", "add_async", "add"], "Tool 'add' is listed twice"),
    ],
)
async def test_a_bad_request_is_refused_and_nothing_runs_or_is_stored(
    text: str, model_name: str | None, tool_names: list[str] | None, message: str
) -> None:
    session, agent = await open_session()

    with pytest.raises(NotAllowedError, match=message):
        await session.send_turn(text, model_name, tool_names)

    assert agent.calls == []
    assert await session.history() == []


async def test_a_busy_session_refuses_the_turn_without_running_the_agent() -> None:
    memory = InMemoryMemory()
    session, agent = await open_session(memory=memory)
    async with memory.turn_slot(session.session_id):
        with pytest.raises(SessionBusyError):
            await session.send_turn("hello")

    assert agent.calls == []
