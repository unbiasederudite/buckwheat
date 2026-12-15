"""Shared pieces of the live tests: the skip marks, real Models and Agents, a session opener."""

import os
from typing import Any

import pytest

from buckwheat.message import ToolCallPart, ToolResultPart
from buckwheat.model import Model
from buckwheat.tools.base import Tool
from buckwheat.turn import Turn
from e2e_support import make_agent
from fakes import AgentSession, make_session, python_tool

LIVE = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY"),
        reason="OPENAI_API_KEY is not set; `make live` loads it from .env",
    ),
]
PARAMS = {"temperature": 0, "max_tokens": 150}
SMALL = Model(
    litellm_id="openai/gpt-6-luna",
    litellm_params={"timeout": 30, "num_retries": 1, "reasoning_effort": "none"},
)
BAD_KEY = Model(
    litellm_id="openai/gpt-6-luna",
    litellm_params={"api_key": "sk-not-a-real-key", "num_retries": 0, "reasoning_effort": "none"},
)


async def live_session(
    tools: list[Tool] | None = None, model: Model = SMALL, **fields: Any
) -> AgentSession:
    """Create a Session of a real Agent; its Tools are `add`, `greet` and `as_dict` if omitted."""
    fields = {
        "instructions": "Follow the user's instructions exactly. Be brief.",
        "model_params": PARAMS,
        **fields,
    }
    tools = [python_tool(name) for name in ("add", "greet", "as_dict")] if tools is None else tools
    return await make_session(make_agent(model, tools, **fields))


def tool_calls(turn: Turn) -> list[ToolCallPart]:
    """List the tool calls in the response of a Turn."""
    return [
        part
        for message in turn.response_messages
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]


def tool_results(turn: Turn) -> list[ToolResultPart]:
    """List the tool results in the response of a Turn."""
    return [
        part
        for message in turn.response_messages
        for part in message.parts
        if isinstance(part, ToolResultPart)
    ]
