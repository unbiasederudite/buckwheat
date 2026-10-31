"""The contract every Framework adapter fulfils."""

from typing import Protocol

from agent.messages import Message


class Framework(Protocol):
    """Executes a Turn over a neutral history."""

    async def run(self, history: list[Message]) -> list[Message]:
        """Produce the Messages that respond to the last Message in the history.

        Args:
            history: All Messages so far, ending with the new user Message.

        Returns:
            The Messages produced in response.
        """
        ...
