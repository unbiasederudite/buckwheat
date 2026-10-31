"""Real calls to a model provider; opt-in with `make live`, needs OPENAI_API_KEY in .env."""

import json
import os
from pathlib import Path

import pytest
from dotenv import dotenv_values

from agent.agent import Agent
from agent.config import load_config
from agent.engine import Engine
from agent.exceptions import TurnFailedError
from agent.frameworks.completion import CompletionFramework
from agent.memory.in_memory import InMemoryMemory
from agent.model import Model

pytestmark = pytest.mark.live

LIVE_MODEL_ID = os.environ.get("AGENT_LIVE_MODEL", "openai/gpt-4o-mini")
LIVE_PARAMS = {"max_tokens": 40, "temperature": 0}

AGENT = Agent(
    instructions="You are a terse assistant. Answer in one short sentence.",
    framework_name="completion",
    allowed_model_names=["live", "bogus"],
    default_model_name="live",
)


@pytest.fixture
def live_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable, value in dotenv_values(Path(__file__).parent.parent / ".env").items():
        if value and variable not in os.environ:
            monkeypatch.setenv(variable, value)
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set; put it in .env")


@pytest.fixture
def engine(live_environment: None) -> Engine:
    models = {
        "live": Model(litellm_model_id=LIVE_MODEL_ID, litellm_params=LIVE_PARAMS),
        "bogus": Model(
            litellm_model_id="openai/this-model-does-not-exist", litellm_params=LIVE_PARAMS
        ),
    }
    return Engine(
        {"completion": CompletionFramework()}, {"helper": AGENT}, models, InMemoryMemory()
    )


async def test_a_real_turn_returns_a_response_message_and_counts_tokens(engine: Engine) -> None:
    session_id = await engine.create_session()

    turn = await engine.send_turn(
        session_id, "Reply with the single word: pong.", agent_name="helper"
    )

    assert turn.response_messages[0].parts[0].text.strip()
    assert turn.usage.input_tokens > 0
    assert turn.usage.output_tokens > 0


async def test_later_turns_see_earlier_ones(engine: Engine) -> None:
    session_id = await engine.create_session()
    await engine.send_turn(session_id, "Hi, I'm Ada.", agent_name="helper")

    turn = await engine.send_turn(session_id, "What is my name?", agent_name="helper")

    assert "ada" in turn.response_messages[0].parts[0].text.lower()


async def test_an_unknown_model_fails_the_turn_without_touching_history(engine: Engine) -> None:
    session_id = await engine.create_session()
    await engine.send_turn(session_id, "Reply with the single word: pong.", agent_name="helper")
    before = await engine.history(session_id)

    with pytest.raises(TurnFailedError):
        await engine.send_turn(
            session_id, "this fails", agent_name="helper", requested_model_name="bogus"
        )

    assert await engine.history(session_id) == before


async def test_an_engine_built_from_a_config_file_runs_a_real_turn(
    live_environment: None, tmp_path: Path
) -> None:
    config_data = {
        "models": {"live": {"litellm_model_id": LIVE_MODEL_ID, "litellm_params": LIVE_PARAMS}},
        "frameworks": {"completion": {"type": "completion"}},
        "agents": {
            "helper": AGENT.model_copy(update={"allowed_model_names": ["live"]}).model_dump()
        },
        "library_settings": {"litellm": {"suppress_debug_info": True}},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config_data))
    engine = Engine.from_config(load_config(config_path))
    session_id = await engine.create_session()

    turn = await engine.send_turn(
        session_id, "Reply with the single word: pong.", agent_name="helper"
    )

    assert turn.response_messages[0].parts[0].text.strip()
    assert turn.usage.input_tokens > 0
    assert await engine.history(session_id) == [turn.user_message, *turn.response_messages]
