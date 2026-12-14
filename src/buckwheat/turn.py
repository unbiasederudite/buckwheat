"""The Turn, one user Message and the response to it."""

from uuid import uuid4

from pydantic import Field

from buckwheat.message import Message
from buckwheat.model.model_call import ModelCall
from buckwheat.model.spend import Spend
from buckwheat.strict import StrictModel


class Turn(StrictModel):
    """One user Message and the response to it."""

    id: str = Field(default_factory=lambda: uuid4().hex)
    """The id of the Turn."""

    agent_name: str
    """The name of the Agent that ran the Turn."""

    user_message: Message
    """The user's Message."""

    response_messages: list[Message] = Field(default_factory=list)
    """What was said: the assistant and tool-result Messages, in order; empty if it failed."""

    model_calls: list[ModelCall] = Field(default_factory=list)
    """What was paid for: the model calls of the Turn, in the order they were made."""

    @property
    def is_failed(self) -> bool:
        """Whether the Turn failed or was cancelled: it has no response."""
        return not self.response_messages

    @property
    def spend(self) -> Spend:
        """The tokens and cost of all the Turn's model calls."""
        return sum((call.spend for call in self.model_calls), Spend())

    @property
    def context_input_tokens(self) -> int | None:
        """The input tokens read for the Turn, less its own replies; None if no model replied."""
        return self._context_tokens()[0]

    @property
    def context_output_tokens(self) -> int:
        """The output tokens of all the replies in the Turn."""
        return self._context_tokens()[1]

    def _context_tokens(self) -> tuple[int | None, int]:
        # The context input and output tokens, in one pass over the messages.
        spends = {call.message_id: call.spend for call in self.model_calls}
        output_so_far = 0
        # The input of a reply, less the Turn's own replies before it: they count as output.
        last_input: int | None = None
        input_after_tool: int | None = None  # Of the first reply after the last tool result.

        for message in self.response_messages:
            if message.role == "tool":
                input_after_tool = None
            elif (spend := spends.get(message.id)) is not None:
                last_input = spend.input_tokens - output_so_far
                if input_after_tool is None:
                    input_after_tool = last_input
                output_so_far += spend.output_tokens

        # The read is the first reply after the last tool result, or the last reply if none follows.
        read_input = last_input if input_after_tool is None else input_after_tool
        return read_input, output_so_far
