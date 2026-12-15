"""A conversation in which a LangChain Agent follows up on a LangGraph Agent."""

# Run it from the repository root:
#     uv run --env-file .env python -m examples.quick_start.main

import asyncio

from buckwheat import Harness, Model
from buckwheat.agents.langchain import LangChainAgent
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.compactors.summarize import SummarizeCompactor
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.python import PythonTool
from examples.quick_start.graph import build_graph
from examples.quick_start.tools import current_time
from examples.show import show, show_total

# The Model. `litellm_params` go to LiteLLM.
# This OpenAI model needs `reasoning_effort="none"` to use Tools.
model = Model(
    litellm_id="openai/gpt-6-luna",
    litellm_params={"timeout": 60, "reasoning_effort": "none"},
)

# The Tool: a plain function that the model can call.
current_time_tool = PythonTool(function=current_time)

# When a conversation gets long, this replaces older Turns with a summary.
# This short example never gets that long.
compactor = SummarizeCompactor(
    model=model,
    instructions="Summarize the conversation.",
    model_params={"temperature": 0, "max_tokens": 1000},
    # Compact when the context is 80% full.
    threshold=0.8,
    keep_recent_turns=2,
)

# A LangGraph Agent runs the graph that you write.
graph_agent = LangGraphAgent(
    name="graph_agent",
    instructions="You are a helpful assistant.",
    model=model,
    tools=[current_time_tool],
    # The most model calls in one Turn.
    max_model_calls=10,
    compactor=compactor,
    function=build_graph,
)

# A LangChain Agent needs no graph: LangChain runs the tool loop.
langchain_agent = LangChainAgent(
    name="langchain_agent",
    instructions="You are a helpful assistant.",
    model=model,
    tools=[current_time_tool],
    max_model_calls=10,
    compactor=compactor,
)


async def main() -> None:
    """Run two Turns in one Session and print what happened."""
    # The Harness creates Sessions, and this store keeps them in memory.
    session = await Harness(InMemorySessionStore()).create_session()

    show(await session.run_turn(graph_agent, "What time is it in Vienna?"))

    # The Session keeps the conversation, so another Agent can answer about it.
    show(await session.run_turn(langchain_agent, "What did I just ask you?"))

    # The tokens and cost of all Turns of the Session.
    show_total(await session.get_spend())


if __name__ == "__main__":
    asyncio.run(main())
