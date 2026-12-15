"""Two questions to the calculator, the second with another Model and other Tools."""

# Run it from the repository root:
#     uv run --env-file .env python -m examples.static_and_dynamic.main

import asyncio

from buckwheat import Harness, Model
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.python import PythonTool
from examples.show import show, show_total
from examples.static_and_dynamic.graph import build_graph
from examples.static_and_dynamic.tools import divide, multiply

# The Models. `litellm_params` go to LiteLLM.
# These OpenAI models need `reasoning_effort="none"` to use Tools.
model = Model(
    litellm_id="openai/gpt-6-luna",
    litellm_params={"timeout": 60, "reasoning_effort": "none"},
)
other_model = Model(
    litellm_id="openai/gpt-6.1-terra",
    litellm_params={"timeout": 60, "reasoning_effort": "none"},
)

# The dynamic Tools: plain functions that the model can call.
multiply_tool = PythonTool(function=multiply)
divide_tool = PythonTool(function=divide)

# A LangGraph Agent runs the graph that you write.
# Its `model` and `tools` are the defaults of its Turns.
agent = LangGraphAgent(
    name="calculator",
    instructions=(
        "You are a calculator. Use your tools for every calculation. Answer in one full sentence."
    ),
    model=model,
    tools=[multiply_tool],
    # The most model calls in one Turn.
    max_model_calls=10,
    function=build_graph,
)


async def main() -> None:
    """Run two Turns in one Session and print what happened."""
    # The Harness creates Sessions, and this store keeps them in memory.
    session = await Harness(InMemorySessionStore()).create_session()

    show(await session.run_turn(agent, "What is 6 times 7, plus 8?"))

    # Another Model and Tool, for this Turn only. The static ones stay.
    turn = await session.run_turn(
        agent,
        "What is 100 divided by 4, minus 5?",
        model=other_model,
        tools=[divide_tool],
    )
    show(turn)

    # The tokens and cost of all Turns of the Session.
    show_total(await session.get_spend())


if __name__ == "__main__":
    asyncio.run(main())
