"""A short conversation with the quick start's Agent, run from the repository root."""

import asyncio

from buckwheat import Harness, Model
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.compactors.summarize import SummarizeCompactor
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.python import PythonTool
from examples.quick_start.agent import build_graph
from examples.quick_start.tool import current_time

# Which Model to call, and how.
model = Model(litellm_id="openai/gpt-4o-mini", litellm_params={"timeout": 60})

# The docstring and the type hints of the function tell the model how to use it.
current_time_tool = PythonTool(function=current_time)

agent = LangGraphAgent(
    name="simple_agent",
    instructions="You are a helpful assistant.",
    model=model,
    model_params={"temperature": 0.2},
    tools=[current_time_tool],
    max_model_calls=10,
    # When the conversation gets long, replace older Turns with a summary.
    compactor=SummarizeCompactor(
        model=model,
        instructions="Summarize the conversation.",
        model_params={"temperature": 0, "max_tokens": 1000},
        threshold=0.8,
        keep_recent_turns=2,
    ),
    entrypoint=build_graph,
)


async def main() -> None:
    """Ask the Agent two questions and print its replies and the Session's spend."""
    session = await Harness(InMemorySessionStore()).create_session()

    turn = await session.run_turn(agent, "What time is it in Vienna?")
    print(turn.response_messages[-1].text)

    # The Session keeps the Conversation, so the Agent can answer a follow-up.
    follow_up = await session.run_turn(agent, "What did I just ask you?")
    print(follow_up.response_messages[-1].text)

    print(await session.get_spend())


if __name__ == "__main__":
    asyncio.run(main())
