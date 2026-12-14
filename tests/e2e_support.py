"""Helpers for end-to-end tests: Models, Agents and Compactors pointed at a scripted provider."""

import asyncio
from collections.abc import Callable
from typing import Any

import examples.quick_start.agent

import sample_graphs
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.compactors.summarize import SummarizeCompactor
from buckwheat.model import Model
from buckwheat.tools.base import Tool
from fakes import COMPACTOR_SETTINGS
from scripted_provider import Reply, ScriptedProvider

Scripted = Callable[..., ScriptedProvider]  # The `scripted` fixture.
Serve = Callable[[Callable[[dict[str, Any]], Reply]], ScriptedProvider]  # The `serve` fixture.
TOOL_LOOP = examples.quick_start.agent.build_graph
SINGLE = sample_graphs.build_single


def make_model(
    provider: ScriptedProvider,
    context_window: int | None = None,
    litellm_id: str = "openai/gpt-4o-mini",
    **litellm_params: Any,
) -> Model:
    """Make a Model that calls the provider, with no retries and a timeout of 10 seconds."""
    return Model(
        litellm_id=litellm_id,
        litellm_params={
            "api_base": provider.url,
            "num_retries": 0,
            "timeout": 10,
            **litellm_params,
        },
        context_window=context_window,
    )


def make_agent(
    model: Model,
    tools: list[Tool] | None = None,
    entrypoint: Callable[..., Any] | None = None,
    **fields: Any,
) -> LangGraphAgent:
    """Make a LangGraph Agent; it runs the tool loop if it has Tools, a single reply if not."""
    return LangGraphAgent(
        **{
            "name": "assistant",
            "instructions": "Answer briefly.",
            "model": model,
            "tools": tools or [],
            "entrypoint": entrypoint or (TOOL_LOOP if tools else SINGLE),
            **fields,
        }
    )


def make_compactor(model: Model, **settings: Any) -> SummarizeCompactor:
    """Make a SummarizeCompactor with the test settings, changed by the given ones."""
    return SummarizeCompactor(**{**COMPACTOR_SETTINGS, "model": model, **settings})


async def wait_until(condition: Callable[[], bool]) -> None:
    """Wait for what a test depends on: a fixed sleep may be too short on a busy machine."""
    async with asyncio.timeout(30):
        while not condition():  # noqa: ASYNC110  (set by another thread, not an asyncio.Event)
            await asyncio.sleep(0.01)
