"""Real calls to a model provider; opt-in with `make live`, needs OPENAI_API_KEY set."""

from datetime import datetime

import examples.quick_start.agent
import examples.quick_start.tool
import pytest

import sample_graphs
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.exceptions import TurnFailedError
from buckwheat.message import ToolResultPart
from buckwheat.tools.python import PythonTool
from fakes import AgentSession, by_model, make_session
from live_support import LIVE, PARAMS, SMALL

pytestmark = LIVE

BOGUS_MODEL = SMALL.model_copy(update={"litellm_id": "openai/this-model-does-not-exist"})
AGENT = LangGraphAgent(
    name="helper",
    instructions="You are a terse assistant. Answer in one short sentence.",
    model=SMALL,
    model_params=PARAMS,
    entrypoint=sample_graphs.build_single,
)


@pytest.fixture
async def session() -> AgentSession:
    return await make_session(AGENT)


async def test_a_real_turn_returns_a_response_message_and_counts_tokens(
    session: AgentSession,
) -> None:
    turn = await session.run_turn("Reply with the single word: pong.")

    assert turn.response_messages[0].text.strip()
    [model_id] = by_model(turn)
    assert model_id.startswith("gpt-4o-mini")
    assert turn.spend.input_tokens > 0
    assert turn.spend.output_tokens > 0
    assert turn.spend.cost_usd is not None
    assert turn.spend.cost_usd > 0


async def test_later_turns_see_earlier_ones(session: AgentSession) -> None:
    await session.run_turn("Hi, I'm Ada.")

    turn = await session.run_turn("What is my name?")

    assert "ada" in turn.response_messages[0].text.lower()


async def test_an_unknown_model_fails_the_turn_without_touching_the_conversation(
    session: AgentSession,
) -> None:
    await session.run_turn("Reply with the single word: pong.")
    before = await session.get_messages()

    with pytest.raises(TurnFailedError):
        await session.run_turn("this fails", model=BOGUS_MODEL)

    assert await session.get_messages() == before


async def test_a_real_turn_calls_a_tool_and_answers_with_its_result() -> None:
    current_time = PythonTool(function=examples.quick_start.tool.current_time)
    agent = LangGraphAgent(
        name="helper",
        instructions="Answer briefly. Always use the current_time tool for the time.",
        model=SMALL,
        model_params=PARAMS,
        entrypoint=examples.quick_start.agent.build_graph,
        tools=[current_time],
    )
    session = await make_session(agent)

    turn = await session.run_turn("What time is it in UTC right now?")

    assert [message.role for message in turn.response_messages] == [
        "assistant",
        "tool",
        "assistant",
    ]
    result = turn.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert not result.is_error
    assert datetime.fromisoformat(result.text).utcoffset() is not None
    assert turn.response_messages[2].text.strip()
