"""Shared pieces of the live tests: the skip marks, configs of real models, a session opener."""

import os
from pathlib import Path
from typing import Any

import pytest

from buckwheat.messages import ToolCallPart, ToolResultPart
from buckwheat.model import Model
from buckwheat.turn import Turn
from e2e_support import SINGLE, TOOL_LOOP, TOOLS, session_from_config, tool_agent
from fakes import AgentSession

LIVE = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY"),
        reason="OPENAI_API_KEY is not set; `make live` loads it from .env",
    ),
]
PARAMS = {"temperature": 0, "max_tokens": 150}


def live_config(
    *,
    agents: dict[str, Any] | None = None,
    tools: dict[str, Any] | None = None,
    compactor: dict[str, Any] | None = None,
    context_window: int | None = None,
    limits: dict[str, Any] | None = None,
    tool_fields: dict[str, dict[str, Any]] | None = None,
    model_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Make a config of real models (`small`, `large`, `bad_key`), the test tools and the Agents.

    `tool_fields` and `model_fields` add fields to the entries of the tools and of `small` and
    `large`; `limits` are top-level keys; `tools` replaces the test tools.
    """
    default_agents = {
        "assistant": tool_agent(["add", "greet", "as_dict"], model_params=PARAMS),
        "plain": {
            "type": "langgraph",
            "instructions": "Answer in one short sentence.",
            "model": "small",
            "model_params": PARAMS,
            "entrypoint": SINGLE,
        },
    }
    window = {} if context_window is None else {"context_window": context_window}
    fields = {**window, **(model_fields or {})}
    config: dict[str, Any] = {
        "session_store": {"type": "in_memory"},
        "models": {
            "small": {"litellm_model_id": "openai/gpt-4o-mini", **fields},
            "large": {"litellm_model_id": "openai/gpt-4o", **fields},
            "bad_key": {
                "litellm_model_id": "openai/gpt-4o-mini",
                "litellm_params": {"api_key": "sk-not-a-real-key", "num_retries": 0},
                **window,
            },
        },
        "tools": tools
        if tools is not None
        else {
            name: {"type": "python", "function": path, **(tool_fields or {}).get(name, {})}
            for name, path in TOOLS.items()
        },
        "agents": agents or default_agents,
        **(limits or {}),
    }
    if compactor is not None:
        config["agents"] = {
            name: {**entry, "compactor": compactor} for name, entry in config["agents"].items()
        }
    return config


def example_config(**changes: Any) -> dict[str, Any]:
    """Make a config in the shape of the quick start's `config.json`, with every limit set."""
    compactor = changes.pop("compactor", None)  # It belongs to the Agent.
    config = live_config(
        compactor=compactor,
        tools={
            "current_time": {
                "type": "python",
                "function": "examples.quick_start.tools:current_time",
                "max_result_chars": 2000,
            }
        },
        agents={
            "assistant": {
                "type": "langgraph",
                "instructions": "Follow the user's instructions exactly. Be brief.",
                "model": "small",
                "model_params": {"temperature": 0, "max_tokens": 150},
                "tools": ["current_time"],
                "max_model_calls": 6,
                "entrypoint": TOOL_LOOP,
            }
        },
        model_fields={"litellm_params": {"timeout": 30, "num_retries": 1}},
    )
    del config["models"]["bad_key"]
    return {**config, **changes}


def named_model(name: str) -> Model:
    """Make a Model of the config made by `live_config`."""
    return Model.model_validate(live_config()["models"][name])


async def open_config_session(
    tmp_path: Path, data: dict[str, Any], agent_name: str = "assistant"
) -> AgentSession:
    """Write the config to a file, build the Harness from it and create a Session."""
    return await session_from_config(tmp_path, data, agent_name)


async def open_live_session(
    tmp_path: Path, agent_name: str = "assistant", **config_fields: Any
) -> AgentSession:
    """Create a Session of a config made by `live_config`."""
    return await open_config_session(tmp_path, live_config(**config_fields), agent_name)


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
