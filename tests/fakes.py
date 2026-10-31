"""Fakes used by the tests."""

from agent.messages import Message, TextPart


class EchoFramework:
    """A Framework that replies with the last user text prefixed by 'echo: '."""

    async def run(self, history: list[Message]) -> list[Message]:
        """Echo the text of the last Message.

        Args:
            history: All Messages so far, ending with the new user Message.

        Returns:
            A single assistant Message.
        """
        text = history[-1].parts[0].text
        return [Message(role="assistant", parts=[TextPart(text=f"echo: {text}")])]
