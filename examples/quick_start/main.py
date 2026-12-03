"""A short conversation with the Agent of `config.json`, run from the repository root."""

import asyncio
from pathlib import Path

from buckwheat import build_session_manager, load_config


async def main() -> None:
    """Ask the example Agent two questions and print its replies, the tokens and the cost."""
    manager = build_session_manager(load_config(Path(__file__).parent / "config.json"))
    session = await manager.create_session("simple_agent")

    turn = await session.send_turn("What time is it in Vienna?")
    print(turn.response_messages[-1].text)

    # The Session keeps the history, so the Agent can answer a follow-up.
    follow_up = await session.send_turn("What did I just ask you?")
    print(follow_up.response_messages[-1].text)

    print(await session.usage(), await session.cost())


if __name__ == "__main__":
    asyncio.run(main())
