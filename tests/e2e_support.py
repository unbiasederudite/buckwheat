"""Helpers for end-to-end tests: a config file pointed at a scripted provider."""

import asyncio
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from buckwheat.bootstrap import build_session_manager
from buckwheat.config import load_config
from buckwheat.logs import JsonFormatter
from buckwheat.manager import SessionManager
from buckwheat.session import Session
from scripted_provider import ScriptedProvider

TOOLS = {
    "add": "tool_samples:add",
    "add_async": "tool_samples:add_async",
    "greet": "tool_samples:greet",
    "as_dict": "tool_samples:as_dict",
    "fails": "tool_samples:fails",
    "leaks_secret": "tool_samples:leaks_secret",
    "repeat": "tool_samples:repeat",
    "sleep_async": "tool_samples:sleep_async",
    "sleep_sync": "tool_samples:sleep_sync",
}
TOOL_LOOP = "examples.quick_start.simple_agent:build_graph"
SINGLE = "sample_graphs:build_single"


def print_logs(level: str = "DEBUG", formatter: logging.Formatter | None = None) -> None:
    """Print the package's events to stderr, as an application would; as JSON lines by default."""
    handler = logging.StreamHandler()
    handler.setFormatter(formatter or JsonFormatter())
    logger = logging.getLogger("buckwheat")
    logger.addHandler(handler)
    logger.setLevel(level)


def tool_agent(
    tool_names: list[str],
    entrypoint: str = TOOL_LOOP,
    model_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Make the config entry of a LangGraph Agent that may use the named Tools."""
    return {
        "type": "langgraph",
        "instructions": "Use the tools when they help.",
        "model_name": "small",
        "model_params": model_params or {},
        "tool_names": tool_names,
        "entrypoint": entrypoint,
    }


def make_config(
    provider: ScriptedProvider,
    *,
    params: dict[str, Any] | None = None,
    agents: dict[str, Any] | None = None,
    compaction: dict[str, Any] | None = None,
    context_window: int | None = None,
    limits: dict[str, Any] | None = None,
    tool_fields: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Make a config with two models, the test tools and the given or two default Agents."""
    litellm_params = {"api_base": provider.url, "num_retries": 0, "timeout": 10, **(params or {})}
    default_agents = {
        "assistant": tool_agent(["add", "greet"]),
        "plain": {
            "type": "langgraph",
            "instructions": "Answer briefly.",
            "model_name": "small",
            "entrypoint": SINGLE,
        },
    }
    window = {} if context_window is None else {"context_window": context_window}
    config: dict[str, Any] = {
        "memory": {"type": "in_memory"},
        "models": {
            "small": {
                "litellm_model_id": "openai/gpt-4o-mini",
                "litellm_params": litellm_params,
                **window,
            },
            "large": {
                "litellm_model_id": "openai/gpt-4o",
                "litellm_params": litellm_params,
                **window,
            },
        },
        "tools": {
            name: {"type": "python", "path": path, **(tool_fields or {}).get(name, {})}
            for name, path in TOOLS.items()
        },
        "agents": agents or default_agents,
    }
    if compaction is not None:
        config["compaction"] = compaction
    return {**config, **(limits or {})}


def build_manager(tmp_path: Path, config: dict[str, Any]) -> SessionManager:
    """Write the config to a file and build the SessionManager from it, as an application would."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    loaded = load_config(path)
    return build_session_manager(loaded)


async def wait_until(condition: Callable[[], bool]) -> None:
    """Wait for what a test depends on: a fixed sleep may be too short on a busy machine."""
    async with asyncio.timeout(5):
        while not condition():  # noqa: ASYNC110  (set by another thread, not an asyncio.Event)
            await asyncio.sleep(0.01)


async def open_session(
    tmp_path: Path,
    provider: ScriptedProvider,
    agent_name: str = "assistant",
    *,
    params: dict[str, Any] | None = None,
    agents: dict[str, Any] | None = None,
    compaction: dict[str, Any] | None = None,
    context_window: int | None = None,
    limits: dict[str, Any] | None = None,
    tool_fields: dict[str, dict[str, Any]] | None = None,
) -> Session:
    """Create a Session of the named Agent in a manager built from a config for the provider."""
    config = make_config(
        provider,
        params=params,
        agents=agents,
        compaction=compaction,
        context_window=context_window,
        limits=limits,
        tool_fields=tool_fields,
    )
    return await build_manager(tmp_path, config).create_session(agent_name)
