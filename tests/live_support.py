"""Shared pieces of the live tests: the skip marks, configs of real models, a session opener."""

import os
from pathlib import Path
from typing import Any

import pytest

from agent.messages import ToolCallPart, ToolResultPart
from agent.session import Session
from agent.turn import Turn
from e2e_support import SINGLE, TOOL_LOOP, TOOLS, build_manager, tool_agent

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
    compaction: dict[str, Any] | None = None,
    context_window: int | None = None,
    limits: dict[str, Any] | None = None,
    tool_fields: dict[str, dict[str, Any]] | None = None,
    model_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A config of real models (`small`, `large`, `bad_key`), all the test tools and the Agents.

    `tool_fields` and `model_fields` add fields to the entries of the tools and of `small` and
    `large`; `limits` are top-level keys; `tools` replaces the test tools.
    """
    default_agents = {
        "assistant": tool_agent(["add", "greet", "as_dict"], model_params=PARAMS),
        "plain": {
            "type": "langgraph",
            "instructions": "Answer in one short sentence.",
            "model_name": "small",
            "model_params": PARAMS,
            "entrypoint": SINGLE,
        },
    }
    window = {} if context_window is None else {"context_window": context_window}
    fields = {**window, **(model_fields or {})}
    config: dict[str, Any] = {
        "memory": {"type": "in_memory"},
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
            name: {"type": "python", "path": path, **(tool_fields or {}).get(name, {})}
            for name, path in TOOLS.items()
        },
        "agents": agents or default_agents,
        "library_settings": {"litellm": {"suppress_debug_info": True}},
        **(limits or {}),
    }
    if compaction is not None:
        config["compaction"] = compaction
    return config


def example_config(**changes: Any) -> dict[str, Any]:
    """A config in the shape of `config.example.json`, with every limit set."""
    config = live_config(
        tools={
            "current_time": {
                "type": "python",
                "path": "examples.tools:current_time",
                "max_result_chars": 2000,
            }
        },
        agents={
            "assistant": {
                "type": "langgraph",
                "instructions": "Follow the user's instructions exactly. Be brief.",
                "model_name": "small",
                "model_params": {"temperature": 0, "max_tokens": 150},
                "tool_names": ["current_time"],
                "max_model_calls": 6,
                "entrypoint": TOOL_LOOP,
            }
        },
        limits={"max_user_message_chars": 2000},
        model_fields={"litellm_params": {"timeout": 30, "num_retries": 1}},
    )
    del config["models"]["bad_key"]
    return {**config, **changes}


async def open_config_session(
    tmp_path: Path, data: dict[str, Any], agent_name: str = "assistant"
) -> Session:
    """Write the config to a file, build the SessionManager from it and create a Session."""
    return await build_manager(tmp_path, data).create_session(agent_name)


async def open_live_session(
    tmp_path: Path, agent_name: str = "assistant", **config_fields: Any
) -> Session:
    """A Session of a config made by `live_config`."""
    return await open_config_session(tmp_path, live_config(**config_fields), agent_name)


def tool_calls(turn: Turn) -> list[ToolCallPart]:
    """The tool calls in the response of a Turn."""
    return [
        part
        for message in turn.response_messages
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]


def tool_results(turn: Turn) -> list[ToolResultPart]:
    """The tool results in the response of a Turn."""
    return [
        part
        for message in turn.response_messages
        for part in message.parts
        if isinstance(part, ToolResultPart)
    ]
