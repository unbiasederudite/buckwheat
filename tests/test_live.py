"""Real calls to a model provider; opt-in with `make live`, needs OPENAI_API_KEY set."""

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.bootstrap import build_harness
from buckwheat.config import load_config
from buckwheat.exceptions import TurnFailedError
from buckwheat.messages import ToolResultPart
from buckwheat.model import Model
from buckwheat.tools.python import PythonTool
from fakes import AgentSession, by_model, make_session, start_session
from live_support import LIVE

pytestmark = LIVE

LIVE_MODEL_ID = os.environ.get("AGENT_LIVE_MODEL", "openai/gpt-4o-mini")
LIVE_PARAMS = {"max_tokens": 40, "temperature": 0}

LIVE_MODEL = Model(litellm_model_id=LIVE_MODEL_ID, litellm_params=LIVE_PARAMS)
BOGUS_MODEL = Model(litellm_model_id="openai/this-model-does-not-exist", litellm_params=LIVE_PARAMS)
AGENT = LangGraphAgent(
    name="helper",
    instructions="You are a terse assistant. Answer in one short sentence.",
    model=LIVE_MODEL,
    entrypoint="sample_graphs:build_single",
)


@pytest.fixture
async def session() -> AgentSession:
    return await make_session(AGENT)


async def test_a_real_turn_returns_a_response_message_and_counts_tokens(
    session: AgentSession,
) -> None:

    turn = await session.run_turn("Reply with the single word: pong.")

    assert turn.response_messages[0].text.strip()
    assert [i.startswith(LIVE_MODEL_ID.split("/")[-1]) for i in by_model(turn)] == [True]
    assert turn.spend.input_tokens > 0
    assert turn.spend.output_tokens > 0
    assert turn.spend.cost_usd is not None
    assert turn.spend.cost_usd > 0


async def test_later_turns_see_earlier_ones(session: AgentSession) -> None:
    await session.run_turn("Hi, I'm Ada.")

    turn = await session.run_turn("What is my name?")

    assert "ada" in turn.response_messages[0].text.lower()


async def test_an_unknown_model_fails_the_turn_without_touching_history(
    session: AgentSession,
) -> None:
    await session.run_turn("Reply with the single word: pong.")
    before = await session.messages()

    with pytest.raises(TurnFailedError):
        await session.run_turn("this fails", model=BOGUS_MODEL)

    assert await session.messages() == before


async def test_a_harness_built_from_a_config_file_runs_a_real_turn(tmp_path: Path) -> None:
    config_data = {
        "session_store": {"type": "in_memory"},
        "models": {"live": {"litellm_model_id": LIVE_MODEL_ID, "litellm_params": LIVE_PARAMS}},
        "agents": {
            "helper": {
                "type": "langgraph",
                "instructions": AGENT.instructions,
                "model": "live",
                "entrypoint": AGENT.entrypoint,
            }
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config_data))
    config = load_config(config_path)
    session = await start_session(build_harness(config), config.agents["helper"])

    turn = await session.run_turn("Reply with the single word: pong.")

    assert turn.response_messages[0].text.strip()
    assert turn.spend.input_tokens > 0
    assert await session.messages() == [turn.user_message, *turn.response_messages]


async def test_a_real_turn_calls_a_tool_and_answers_with_its_result() -> None:
    current_time = PythonTool(function="examples.quick_start.tools:current_time")
    agent = LangGraphAgent(
        name="helper",
        instructions="Answer briefly. Always use the current_time tool for the time.",
        model=LIVE_MODEL,
        entrypoint="examples.quick_start.simple_agent:build_graph",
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
