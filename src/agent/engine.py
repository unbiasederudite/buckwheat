"""Runs Turns."""

from agent.frameworks.base import Framework
from agent.memory.base import Memory
from agent.messages import Message, TextPart
from agent.turn import Turn


class Engine:
    """Runs Turns through a Framework, keeping Sessions in a Memory."""

    def __init__(self, framework: Framework, memory: Memory) -> None:
        """Create an Engine.

        Args:
            framework: The Framework that executes each Turn.
            memory: Where Sessions are stored.
        """
        self._framework = framework
        self._memory = memory

    async def create_session(self) -> str:
        """Create an empty Session.

        Returns:
            The new Session's id.
        """
        return await self._memory.create_session()

    async def history(self, session_id: str) -> list[Message]:
        """Read a Session's Messages.

        Args:
            session_id: The Session to read.

        Returns:
            All Messages of the Session, oldest first.

        Raises:
            SessionNotFound: If the Session does not exist.
        """
        turns = await self._memory.turns(session_id)
        return [message for turn in turns for message in (turn.user, *turn.response)]

    async def send_turn(self, session_id: str, text: str) -> Turn:
        """Run one Turn in a Session.

        Args:
            session_id: The Session to run the Turn in.
            text: The user's message.

        Returns:
            The Turn with the user Message and the response.

        Raises:
            SessionNotFound: If the Session does not exist.
        """
        user = Message(role="user", parts=[TextPart(text=text)])
        response = await self._framework.run([*await self.history(session_id), user])
        turn = Turn(user=user, response=response)
        await self._memory.add_turn(session_id, turn)
        return turn
