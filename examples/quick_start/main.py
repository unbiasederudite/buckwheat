"""A short conversation with the Agent of `config.json`, run from the repository root."""

import asyncio
from pathlib import Path

from buckwheat import build_harness, load_config


async def main() -> None:
    """Ask the example Agent two questions and print its replies, the tokens and the cost."""
    config = load_config(Path(__file__).parent / "config.json")
    agent = config.agents["simple_agent"]
    session = await build_harness(config).create_session()

    turn = await session.run_turn(agent, "What time is it in Vienna?")
    print(turn.response_messages[-1].text)

    # The Session keeps the history, so the Agent can answer a follow-up.
    follow_up = await session.run_turn(agent, "What did I just ask you?")
    print(follow_up.response_messages[-1].text)

    print(await session.get_spend())


if __name__ == "__main__":
    asyncio.run(main())
