"""The Completion, what one model call returned."""

from dataclasses import dataclass

from buckwheat.message import Message
from buckwheat.model.model_call import ModelCall


@dataclass(frozen=True)
class Completion:
    """What one model call returned."""

    message: Message
    """The assistant Message the model wrote."""

    call: ModelCall
    """The record of the call that wrote it."""
