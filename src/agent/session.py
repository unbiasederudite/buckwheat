"""Sessions: one conversation, with the Turns run in it."""

import asyncio
import logging
import time
from collections.abc import Mapping
from uuid import uuid4

from agent.agents.base import Agent
from agent.compaction.base import Compaction
from agent.cost import Cost
from agent.exceptions import (
    CompactionFailedError,
    NotAllowedError,
    TurnFailedError,
    describe_error,
)
from agent.ledger import SpendLedger
from agent.logs import bind_turn, current_turn_fields, milliseconds_since
from agent.memory.base import Memory
from agent.messages import Message, TextPart
from agent.model import Model
from agent.tools.base import Tool
from agent.turn import Turn, completed_messages
from agent.usage import Usage

logger = logging.getLogger(__name__)


class Session:
    """One conversation, run by one Agent, whose Turns are kept in a Memory."""

    def __init__(
        self,
        session_id: str,
        agent_name: str,
        agent: Agent,
        models: Mapping[str, Model],
        tools: Mapping[str, Tool],
        memory: Memory,
        compaction: Compaction | None = None,
        *,
        max_user_message_chars: int | None = None,
    ) -> None:
        """Create a Session handle.

        Args:
            session_id: The Session's id.
            agent_name: The name of the Agent, for the log.
            agent: The Agent that runs the Session's Turns.
            models: The available Models, by name.
            tools: The available Tools, by name.
            memory: Where the Session's Turns are stored.
            compaction: How the Session shrinks its history; none if omitted.
            max_user_message_chars: The most characters of a user message; no limit if omitted.
        """
        self._session_id = session_id
        self._agent_name = agent_name
        self._agent = agent
        self._models = models
        self._tools = tools
        self._memory = memory
        self._compaction = compaction
        self._max_user_message_chars = max_user_message_chars

    @property
    def session_id(self) -> str:
        """The Session's id in the Memory."""
        return self._session_id

    async def history(self) -> list[Message]:
        """Read the Messages of the completed Turns.

        Returns:
            The Messages of the Turns that did not fail, oldest first.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
        """
        return completed_messages(await self._memory.list_turns(self.session_id))

    async def usage(self) -> Usage:
        """Total the tokens consumed by the Session.

        Returns:
            The summed Usage of all the Session's Turns.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
        """
        turns = await self._memory.list_turns(self.session_id)
        return sum((turn.usage for turn in turns), Usage())

    async def cost(self) -> Cost:
        """Total the cost of the Session.

        Returns:
            The summed Cost of all the Session's Turns.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
        """
        turns = await self._memory.list_turns(self.session_id)
        return sum((turn.cost for turn in turns), Cost())

    async def send_turn(
        self,
        text: str,
        requested_model_name: str | None = None,
        offered_tool_names: list[str] | None = None,
    ) -> Turn:
        """Run one Turn with the Session's Agent.

        Args:
            text: The user's message.
            requested_model_name: Name of the Model to use; the Agent's own if omitted.
            offered_tool_names: Names of the Tools to use instead of the Agent's own; an empty
                list means no Tools.

        Returns:
            The Turn with the user Message and the response.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
            NotAllowedError: If the message is blank or longer than the limit, or the Model or a
                Tool is unknown.
            SessionBusyError: If the Session is already running a Turn.
            TurnFailedError: If the Agent or a compaction fails; the failed Turn is stored.
            asyncio.CancelledError: If cancelled; a Turn that has started is saved first.
        """
        self._check_message(text)
        model_name = (
            self._agent.model_name if requested_model_name is None else requested_model_name
        )
        if model_name not in self._models:
            msg = f"Unknown model {model_name!r}"
            raise NotAllowedError(msg)
        model = self._models[model_name]
        tool_names = self._agent.tool_names if offered_tool_names is None else offered_tool_names
        for tool_name in tool_names:
            if tool_name not in self._tools:
                msg = f"Unknown tool {tool_name!r}"
                raise NotAllowedError(msg)
        tools = {tool_name: self._tools[tool_name] for tool_name in tool_names}
        async with self._memory.turn_slot(self.session_id):
            turn_id = uuid4().hex
            with bind_turn(self.session_id, turn_id, self._agent_name):
                return await self._turn(turn_id, text, model, tool_names, tools)

    async def _turn(
        self,
        turn_id: str,
        text: str,
        model: Model,
        tool_names: list[str],
        tools: Mapping[str, Tool],
    ) -> Turn:
        started = time.monotonic()
        turns = await self._memory.list_turns(self.session_id)
        user_message = Message(role="user", parts=[TextPart(text=text)])
        spend_ledger = SpendLedger()
        response_messages, error = await self._run(model, turns, user_message, tools, spend_ledger)
        turn = Turn(
            turn_id=turn_id,
            requested_model_id=model.litellm_model_id,
            offered_tool_names=tool_names,
            user_message=user_message,
            response_messages=response_messages,
            spend=spend_ledger.spend,
            error_message=None if error is None else describe_error(error),
        )
        await self._save(turn, error, started, spend_ledger)
        if isinstance(error, asyncio.CancelledError):
            raise error
        if error is not None:
            raise TurnFailedError(describe_error(error)) from error
        return turn

    async def _save(
        self,
        turn: Turn,
        error: BaseException | None,
        started: float,
        spend_ledger: SpendLedger,
    ) -> None:
        try:
            await self._memory.add_turn(self.session_id, turn)
            context_tokens = spend_ledger.context_tokens
            if turn.error_message is None and context_tokens is not None:
                await self._memory.set_context_tokens(self.session_id, context_tokens)
            final_error = error  # Saved: the Turn's own error, if any.
        except BaseException as save_error:
            final_error = save_error  # A failed save decides how the Turn ended.
            raise
        finally:
            status = "completed" if final_error is None else "failed"
            if isinstance(final_error, asyncio.CancelledError):
                status = "cancelled"
            level = logging.WARNING if status == "failed" else logging.INFO
            logger.log(
                level,
                "turn_finished",
                extra={
                    **current_turn_fields(),
                    "status": status,
                    "requested_model_id": turn.requested_model_id,
                    "offered_tool_names": turn.offered_tool_names,
                    "duration_ms": milliseconds_since(started),
                    "input_tokens": turn.usage.input_tokens,
                    "output_tokens": turn.usage.output_tokens,
                    "cost_usd": turn.cost.usd,
                },
                exc_info=final_error,
            )

    def _check_message(self, text: str) -> None:
        if not text.strip():
            msg = "Cannot send message: it is empty"
            raise NotAllowedError(msg)
        limit = self._max_user_message_chars
        if limit is not None and len(text) > limit:
            msg = f"Cannot send message: {len(text)} characters, the limit is {limit}"
            raise NotAllowedError(msg)

    async def _run(
        self,
        model: Model,
        turns: list[Turn],
        user_message: Message,
        tools: Mapping[str, Tool],
        spend_ledger: SpendLedger,
    ) -> tuple[list[Message], BaseException | None]:
        try:
            if self._compaction is None:
                history = completed_messages(turns)
            else:
                history = await self._compact(self._compaction, model, turns, spend_ledger)
            spend_ledger.limit_calls(self._agent.max_model_calls)  # The summary is not counted.
            history = [*history, user_message]
            return await self._agent.run(model, history, tools, spend_ledger=spend_ledger), None
        except (Exception, asyncio.CancelledError) as error:
            # Returned, not raised: `_turn` stores the failed Turn before the error leaves.
            return [], error

    async def _compact(
        self,
        compaction: Compaction,
        model: Model,
        turns: list[Turn],
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        context_tokens = await self._memory.get_context_tokens(self.session_id)
        started = time.monotonic()
        try:
            if not compaction.should_compact(
                turns, context_tokens=context_tokens, context_window=model.get_context_window()
            ):
                return completed_messages(turns)
            compaction_model = (
                model if compaction.model_name is None else self._models[compaction.model_name]
            ).with_params(compaction.model_params)
            compacted = await compaction.compact(
                turns, model=compaction_model, spend_ledger=spend_ledger
            )
            await self._memory.replace_turns(self.session_id, compacted)
        except asyncio.CancelledError:
            logger.info(
                "compaction_finished",
                extra={
                    **current_turn_fields(),
                    "status": "cancelled",
                    "duration_ms": milliseconds_since(started),
                },
            )
            raise
        except Exception as error:
            logger.warning(
                "compaction_finished",
                extra={
                    **current_turn_fields(),
                    "status": "failed",
                    "duration_ms": milliseconds_since(started),
                },
                exc_info=error,
            )
            msg = f"Cannot compact history (Caused by {describe_error(error)})"
            raise CompactionFailedError(msg) from error
        logger.info(
            "compaction_finished",
            extra={
                **current_turn_fields(),
                "status": "completed",
                "turns_before": len(turns),
                "turns_after": len(compacted),
                "duration_ms": milliseconds_since(started),
            },
        )
        return completed_messages(compacted)
