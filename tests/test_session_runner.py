"""A Session checks a request, then runs its Turn inside the Session's turn slot."""

import pytest

from buckwheat.exceptions import NotAllowedError, SessionBusyError
from buckwheat.session import Session
from buckwheat.session.stored_session import StoredSession
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.python import PythonTool
from fakes import LARGE, SMALL, RecordingAgent

ADD = PythonTool(function="tool_samples:add")
ADD_ASYNC = PythonTool(function="tool_samples:add_async")


async def open_session(
    store: InMemorySessionStore | None = None,
) -> tuple[Session, RecordingAgent]:
    store = store or InMemorySessionStore()
    agent = RecordingAgent(name="helper", instructions="Be brief.", model=SMALL, tools=[ADD])
    session_id = await store.create_session()
    return Session(StoredSession(store, session_id)), agent


async def test_the_turn_has_the_agents_defaults_if_nothing_is_chosen() -> None:
    session, agent = await open_session()

    await session.run_turn(agent, "hello")

    [call] = agent.calls
    assert call.model == SMALL
    assert list(call.tools) == ["add"]
    assert call.messages[-1].text == "hello"


async def test_the_turn_has_the_chosen_model_and_tools() -> None:
    session, agent = await open_session()

    await session.run_turn(agent, "hello", LARGE, [ADD_ASYNC, ADD])

    [call] = agent.calls
    assert call.model == LARGE
    assert list(call.tools) == ["add_async", "add"]


async def test_no_tools_are_offered_if_the_list_is_empty() -> None:
    session, agent = await open_session()

    await session.run_turn(agent, "hello", tools=[])

    assert agent.calls[0].tools == {}


async def test_every_turn_gets_its_own_id() -> None:
    session, agent = await open_session()

    first = await session.run_turn(agent, "one")
    second = await session.run_turn(agent, "two")

    assert first.id
    assert first.id != second.id


@pytest.mark.parametrize(
    ("text", "tools", "message"),
    [
        ("  ", None, "it is empty"),
        ("hi", [ADD, ADD_ASYNC, ADD], "Tool 'add' is listed twice"),
    ],
)
async def test_a_bad_request_is_refused_and_nothing_runs_or_is_stored(
    text: str, tools: list[PythonTool] | None, message: str
) -> None:
    session, agent = await open_session()

    with pytest.raises(NotAllowedError, match=message):
        await session.run_turn(agent, text, tools=tools)

    assert agent.calls == []
    assert await session.get_messages() == []


async def test_a_busy_session_refuses_the_turn_without_running_the_agent() -> None:
    store = InMemorySessionStore()
    session, agent = await open_session(store=store)
    async with store.claim_session(session.id):
        with pytest.raises(SessionBusyError):
            await session.run_turn(agent, "hello")

    assert agent.calls == []


async def test_the_users_message_is_passed_as_the_prompt() -> None:
    session, agent = await open_session()

    turn = await session.run_turn(agent, prompt="hello")

    assert turn.user_message.text == "hello"
