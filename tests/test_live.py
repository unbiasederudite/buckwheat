"""Real calls to a model provider; opt-in with `make live`, needs OPENAI_API_KEY set."""

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from agent.agents.langgraph import LangGraphAgent
from agent.bootstrap import build_session_manager
from agent.config import load_config
from agent.exceptions import TurnFailedError
from agent.manager import SessionManager
from agent.messages import ToolResultPart
from agent.model import Model
from agent.tools.base import Tool
from fakes import make_manager

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY"),
        reason="OPENAI_API_KEY is not set; `make live` loads it from .env",
    ),
]

LIVE_MODEL_ID = os.environ.get("AGENT_LIVE_MODEL", "openai/gpt-4o-mini")
LIVE_PARAMS = {"max_tokens": 40, "temperature": 0}

AGENT = LangGraphAgent(
    instructions="You are a terse assistant. Answer in one short sentence.",
    model_name="live",
    entrypoint="sample_graphs:build_single",
)


@pytest.fixture
def manager() -> SessionManager:
    models = {
        "live": Model(litellm_model_id=LIVE_MODEL_ID, litellm_params=LIVE_PARAMS),
        "bogus": Model(
            litellm_model_id="openai/this-model-does-not-exist", litellm_params=LIVE_PARAMS
        ),
    }
    return make_manager(AGENT, models=models)


async def test_a_real_turn_returns_a_response_message_and_counts_tokens(
    manager: SessionManager,
) -> None:
    session = await manager.create_session("helper")

    turn = await session.send_turn("Reply with the single word: pong.")

    assert turn.response_messages[0].text.strip()
    assert turn.requested_model_id == LIVE_MODEL_ID
    assert [i.startswith(LIVE_MODEL_ID.split("/")[-1]) for i in turn.spend] == [True]
    assert turn.usage.input_tokens > 0
    assert turn.usage.output_tokens > 0
    assert turn.cost.usd is not None
    assert turn.cost.usd > 0


async def test_later_turns_see_earlier_ones(manager: SessionManager) -> None:
    session = await manager.create_session("helper")
    await session.send_turn("Hi, I'm Ada.")

    turn = await session.send_turn("What is my name?")

    assert "ada" in turn.response_messages[0].text.lower()


async def test_an_unknown_model_fails_the_turn_without_touching_history(
    manager: SessionManager,
) -> None:
    session = await manager.create_session("helper")
    await session.send_turn("Reply with the single word: pong.")
    before = await session.history()

    with pytest.raises(TurnFailedError):
        await session.send_turn("this fails", requested_model_name="bogus")

    assert await session.history() == before


async def test_a_session_manager_built_from_a_config_file_runs_a_real_turn(tmp_path: Path) -> None:
    config_data = {
        "models": {"live": {"litellm_model_id": LIVE_MODEL_ID, "litellm_params": LIVE_PARAMS}},
        "agents": {"helper": {"type": "langgraph", **AGENT.model_dump()}},
        "library_settings": {"litellm": {"suppress_debug_info": True}},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config_data))
    manager = build_session_manager(load_config(config_path))
    session = await manager.create_session("helper")

    turn = await session.send_turn("Reply with the single word: pong.")

    assert turn.response_messages[0].text.strip()
    assert turn.usage.input_tokens > 0
    assert await session.history() == [turn.user_message, *turn.response_messages]


async def test_a_real_turn_calls_a_tool_and_answers_with_its_result() -> None:
    agent = LangGraphAgent(
        instructions="Answer briefly. Always use the current_time tool for the time.",
        model_name="live",
        entrypoint="examples.simple_agent:build_graph",
        tool_names=["current_time"],
    )
    models = {"live": Model(litellm_model_id=LIVE_MODEL_ID, litellm_params=LIVE_PARAMS)}
    path = "examples.tools:current_time"
    tools = {"current_time": Tool.build_plugin({"type": "python", "path": path})}
    session = await make_manager(agent, models=models, tools=tools).create_session("helper")

    turn = await session.send_turn("What time is it in UTC right now?")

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
